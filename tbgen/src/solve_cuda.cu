// CUDA version of the generic solver: same algorithm and the same decide() as solveCpu.
// GPU memory: 2-bit status per position + 1 "new this phase" bit per position.
// The int8 result (distance in rounds) is assembled on the host.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <vector>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "pukapuka/tbgen_io.hpp"

namespace pk::tbgen {

namespace {

#define PK_CUDA(call)                                                                                     \
  do {                                                                                                    \
    cudaError_t e_ = (call);                                                                              \
    if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_) + " at " #call); \
  } while (0)

__global__ void phaseKernel(const Tables* __restrict__ gT, const uint32_t* __restrict__ st, uint32_t* __restrict__ fresh,
                            uint64_t words, bool winPhase, int round, unsigned long long* counter) {
  // the tables (about 20 KB) are read with random indices: keep them in shared memory
  // (raw storage: __shared__ variables cannot have constructors)
  __shared__ __align__(8) unsigned char raw[sizeof(Tables)];
  Tables& T = *reinterpret_cast<Tables*>(raw);
  {
    const uint32_t* src = reinterpret_cast<const uint32_t*>(gT);
    uint32_t* dst = reinterpret_cast<uint32_t*>(raw);
    for (int i = threadIdx.x; i < int(sizeof(Tables) / 4); i += blockDim.x) dst[i] = src[i];
  }
  __syncthreads();
  const uint64_t total = T.total;
  auto status = [st](uint64_t i) { return int((st[i >> 4] >> ((i & 15) * 2)) & 3u); };
  unsigned long long local = 0;
  for (uint64_t w = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; w < words; w += uint64_t(gridDim.x) * blockDim.x) {
    uint32_t bits = 0;
    const uint64_t base = w * 32;
    for (int j = 0; j < 32; j++) {
      const uint64_t idx = base + j;
      if (idx >= total) break;
      if (status(idx) != ST_UNKNOWN) continue;
      if (decide(T, idx, winPhase, round, status)) bits |= 1u << j;
    }
    fresh[w] = bits;
    local += __popc(bits);
  }
  if (local) atomicAdd(counter, local);
}

__global__ void mergeKernel(uint32_t* st, const uint32_t* __restrict__ fresh, uint64_t words, uint64_t statusWords, uint32_t value) {
  for (uint64_t w = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; w < words; w += uint64_t(gridDim.x) * blockDim.x) {
    const uint32_t b = fresh[w];
    if (!b) continue;
    uint32_t lo = 0, hi = 0;
    for (int j = 0; j < 16; j++) {
      if (b & (1u << j)) lo |= value << (2 * j);
      if (b & (1u << (j + 16))) hi |= value << (2 * j);
    }
    st[2 * w] |= lo;
    if (2 * w + 1 < statusWords) st[2 * w + 1] |= hi;
  }
}

}  // namespace

bool cudaAvailable() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

int solveCuda(const Tables& T, std::vector<int8_t>& values, int device, const Logger& log) {
  PK_CUDA(cudaSetDevice(device));
  cudaDeviceProp prop;
  PK_CUDA(cudaGetDeviceProperties(&prop, device));
  const uint64_t words = (T.total + 31) / 32;
  const uint64_t statusWords = (T.total + 15) / 16;
  if (log) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "GPU %s, %.1f GiB; needs %.2f GiB", prop.name, prop.totalGlobalMem / double(1ull << 30),
                  (statusWords + words) * 4.0 / double(1ull << 30));
    log(buf);
  }
  Tables* dT = nullptr;
  uint32_t *dSt = nullptr, *dFresh = nullptr, *hFresh = nullptr;
  std::vector<uint32_t> pageable;  // fallback when pinned memory is not available (e.g. WSL2 limits)
  bool pinned = false;
  unsigned long long* dCount = nullptr;
  PK_CUDA(cudaMalloc(&dT, sizeof(Tables)));
  PK_CUDA(cudaMemcpy(dT, &T, sizeof(Tables), cudaMemcpyHostToDevice));
  PK_CUDA(cudaMalloc(&dSt, statusWords * 4));
  PK_CUDA(cudaMemset(dSt, 0, statusWords * 4));
  PK_CUDA(cudaMalloc(&dFresh, words * 4));
  PK_CUDA(cudaMalloc(&dCount, sizeof(unsigned long long)));
  // results are copied back in chunks through a small staging buffer (pinned if possible)
  const uint64_t chunkWords = std::min<uint64_t>(words, uint64_t(64) << 20);  // 256 MiB
  if (cudaMallocHost(&hFresh, chunkWords * 4) == cudaSuccess) {
    pinned = true;
  } else {
    cudaGetLastError();  // clear the error
    pageable.resize(chunkWords);
    hFresh = pageable.data();
    if (log) log("note: pinned host memory unavailable, using pageable memory (slightly slower copies)");
  }
  values.assign(T.total, 0);
  const int threads = 128;
  const int blocks = prop.multiProcessorCount * 8;
  auto t0 = std::chrono::steady_clock::now();
  int round = 1;
  for (;; round++) {
    uint64_t newInRound = 0;
    for (int phase = 0; phase < 2; phase++) {
      const bool winPhase = phase == 0;
      PK_CUDA(cudaMemset(dCount, 0, sizeof(unsigned long long)));
      phaseKernel<<<blocks, threads>>>(dT, dSt, dFresh, words, winPhase, round, dCount);
      PK_CUDA(cudaGetLastError());
      unsigned long long found = 0;
      PK_CUDA(cudaMemcpy(&found, dCount, sizeof found, cudaMemcpyDeviceToHost));
      if (found) {
        mergeKernel<<<blocks, threads>>>(dSt, dFresh, words, statusWords, winPhase ? uint32_t(ST_WIN) : uint32_t(ST_LOSS));
        PK_CUDA(cudaGetLastError());
        const int r = round < 127 ? round : 127;  // distance saturates beyond 127 rounds
        for (uint64_t w0 = 0; w0 < words; w0 += chunkWords) {
          const uint64_t nw = std::min(chunkWords, words - w0);
          PK_CUDA(cudaMemcpy(hFresh, dFresh + w0, nw * 4, cudaMemcpyDeviceToHost));
          applyFresh(values, hFresh, nw, int8_t(winPhase ? r : -r), w0);
        }
      }
      newInRound += found;
      if (log) {
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        char buf[160];
        std::snprintf(buf, sizeof buf, "round %3d %-4s: %14llu new  (%.0f s)", round, winPhase ? "win" : "loss", found, s);
        log(buf);
      }
    }
    if (!newInRound) break;
  }
  cudaFree(dT);
  cudaFree(dSt);
  cudaFree(dFresh);
  cudaFree(dCount);
  if (pinned) cudaFreeHost(hFresh);
  return round - 1;
}

}  // namespace pk::tbgen
