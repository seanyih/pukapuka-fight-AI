#include "net.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pkw {

namespace {
enum OpType { CONV = 1, ADD = 2, RELU = 3, FLATTEN = 4, GEMM = 5, SOFTPLUS = 6, SCALE = 7 };
constexpr uint32_t NONE = 0xFFFFFFFFu;

struct Reader {
  const uint8_t* p;
  const uint8_t* end;
  bool ok = true;
  uint32_t u32() {
    if (end - p < 4) { ok = false; return 0; }
    uint32_t v;
    std::memcpy(&v, p, 4);
    p += 4;
    return v;
  }
  bool floats(std::vector<float>& out, size_t n) {
    if (size_t(end - p) < n * 4) { ok = false; return false; }
    out.resize(n);
    std::memcpy(out.data(), p, n * 4);
    p += n * 4;
    return true;
  }
};
}  // namespace

bool Net::load(const uint8_t* data, size_t size, std::string* error) {
  auto fail = [&](const char* why) {
    if (error) *error = why;
    loaded_ = false;
    return false;
  };
  Reader r{data, data + size};
  if (size < 8 || std::memcmp(data, "PKN1", 4) != 0) return fail("not a .pkn file");
  r.p += 4;
  if (r.u32() != 1) return fail("unsupported .pkn version");
  cols_ = int(r.u32());
  rows_ = int(r.u32());
  planes_ = int(r.u32());
  actions_ = int(r.u32());
  const uint32_t nt = r.u32(), nops = r.u32();
  if (!r.ok || cols_ <= 0 || rows_ <= 0 || cols_ * rows_ > 64 || nt > 4096 || nops > 4096) return fail("bad header");
  n_ = cols_ * rows_;
  t_.assign(nt, Tensor());
  for (auto& t : t_) {
    t.kind = int(r.u32());
    t.size = int(r.u32());
    if (t.size <= 0 || t.size > (1 << 20)) return fail("bad tensor");
    t.data.assign(size_t(t.kind == 0 ? t.size * n_ : t.size), 0.0f);
  }
  auto tid = [&](uint32_t v) { return v < nt ? int(v) : -1; };
  ops_.clear();
  std::vector<float> tmp;
  for (uint32_t i = 0; i < nops && r.ok; i++) {
    Op op;
    op.type = int(r.u32());
    switch (op.type) {
      case CONV: {
        op.a = tid(r.u32());
        op.out = tid(r.u32());
        op.cin = int(r.u32());
        op.cout = int(r.u32());
        op.k = int(r.u32());
        if (op.a < 0 || op.out < 0 || (op.k != 1 && op.k != 3)) return fail("bad conv");
        const int kk = op.k * op.k;
        if (!r.floats(tmp, size_t(op.cout) * op.cin * kk) || !r.floats(op.bias, op.cout)) return fail("truncated conv");
        // ONNX [cout][cin][kh][kw] -> [tap][cin][cout] (cout innermost for vectorisation)
        op.w.assign(tmp.size(), 0.0f);
        for (int co = 0; co < op.cout; co++)
          for (int ci = 0; ci < op.cin; ci++)
            for (int k = 0; k < kk; k++) op.w[(size_t(k) * op.cin + ci) * op.cout + co] = tmp[(size_t(co) * op.cin + ci) * kk + k];
        if (t_[op.a].kind != 0 || t_[op.a].size != op.cin || t_[op.out].kind != 0 || t_[op.out].size != op.cout)
          return fail("conv shape mismatch");
        break;
      }
      case ADD:
        op.a = tid(r.u32());
        op.b = tid(r.u32());
        op.out = tid(r.u32());
        if (op.a < 0 || op.b < 0 || op.out < 0 || t_[op.a].data.size() != t_[op.b].data.size() ||
            t_[op.a].data.size() != t_[op.out].data.size())
          return fail("bad add");
        break;
      case RELU:
      case SOFTPLUS:
      case FLATTEN:
        op.a = tid(r.u32());
        op.out = tid(r.u32());
        if (op.a < 0 || op.out < 0 || t_[op.a].data.size() != t_[op.out].data.size()) return fail("bad unary op");
        break;
      case SCALE:
        op.a = tid(r.u32());
        op.out = tid(r.u32());
        if (op.a < 0 || op.out < 0 || !r.floats(tmp, 1) || t_[op.a].data.size() != t_[op.out].data.size()) return fail("bad scale");
        op.scale = tmp[0];
        break;
      case GEMM:
        op.a = tid(r.u32());
        op.out = tid(r.u32());
        op.cin = int(r.u32());
        op.cout = int(r.u32());
        if (op.a < 0 || op.out < 0 || t_[op.a].kind != 1 || t_[op.a].size != op.cin || t_[op.out].size != op.cout)
          return fail("bad gemm");
        if (!r.floats(op.w, size_t(op.cin) * op.cout) || !r.floats(op.bias, op.cout)) return fail("truncated gemm");
        break;
      default:
        return fail("unknown op");
    }
    ops_.push_back(std::move(op));
  }
  uint32_t o[3] = {r.u32(), r.u32(), r.u32()};
  if (!r.ok) return fail("truncated file");
  outPolicy_ = tid(o[0]);
  outWdl_ = tid(o[1]);
  outMl_ = o[2] == NONE ? -1 : tid(o[2]);
  if (outPolicy_ < 0 || outWdl_ < 0 || int(t_[outPolicy_].data.size()) != actions_ || t_[outWdl_].data.size() != 3)
    return fail("bad outputs");
  if (t_[0].kind != 0 || t_[0].size != planes_) return fail("bad input tensor");
  nb_.assign(size_t(n_) * 9, -1);
  for (int s = 0; s < n_; s++) {
    const int r0 = s / cols_, c0 = s % cols_;
    for (int dr = -1; dr <= 1; dr++)
      for (int dc = -1; dc <= 1; dc++) {
        const int rr = r0 + dr, cc = c0 + dc;
        if (rr >= 0 && rr < rows_ && cc >= 0 && cc < cols_) nb_[size_t(s) * 9 + (dr + 1) * 3 + (dc + 1)] = rr * cols_ + cc;
      }
  }
  loaded_ = true;
  return true;
}

void Net::conv(const Op& op) {
  const float* in = t_[op.a].data.data();
  float* out = t_[op.out].data.data();
  const int cin = op.cin, cout = op.cout;
  for (int s = 0; s < n_; s++) {
    float* o = out + size_t(s) * cout;
    std::memcpy(o, op.bias.data(), sizeof(float) * cout);
    for (int k = 0; k < op.k * op.k; k++) {
      const int src = op.k == 1 ? s : nb_[size_t(s) * 9 + k];
      if (src < 0) continue;
      const float* x = in + size_t(src) * cin;
      const float* w = op.w.data() + size_t(k) * cin * cout;
      for (int ci = 0; ci < cin; ci++) {
        const float v = x[ci];
        if (v == 0.0f) continue;  // inputs and ReLU outputs are sparse
        const float* wr = w + size_t(ci) * cout;
        for (int co = 0; co < cout; co++) o[co] += v * wr[co];
      }
    }
  }
}

void Net::gemm(const Op& op) {
  const float* x = t_[op.a].data.data();
  float* y = t_[op.out].data.data();
  const int nin = op.cin;
  for (int j = 0; j < op.cout; j++) {
    const float* w = op.w.data() + size_t(j) * nin;
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    int i = 0;
    for (; i + 4 <= nin; i += 4) {
      acc0 += w[i] * x[i];
      acc1 += w[i + 1] * x[i + 1];
      acc2 += w[i + 2] * x[i + 2];
      acc3 += w[i + 3] * x[i + 3];
    }
    for (; i < nin; i++) acc0 += w[i] * x[i];
    y[j] = op.bias[j] + (acc0 + acc1) + (acc2 + acc3);
  }
}

bool Net::forward(const float* planes, float* policy, float* wdl, float* movesLeft) {
  if (!loaded_) return false;
  float* in = t_[0].data.data();
  for (int c = 0; c < planes_; c++)
    for (int s = 0; s < n_; s++) in[size_t(s) * planes_ + c] = planes[size_t(c) * n_ + s];
  for (const Op& op : ops_) {
    std::vector<float>& out = t_[op.out].data;
    const std::vector<float>& a = t_[op.a].data;
    switch (op.type) {
      case CONV: conv(op); break;
      case GEMM: gemm(op); break;
      case ADD: {
        const std::vector<float>& b = t_[op.b].data;
        for (size_t i = 0; i < out.size(); i++) out[i] = a[i] + b[i];
        break;
      }
      case RELU:
        for (size_t i = 0; i < out.size(); i++) out[i] = a[i] > 0 ? a[i] : 0.0f;
        break;
      case SOFTPLUS:
        for (size_t i = 0; i < out.size(); i++) out[i] = a[i] > 20 ? a[i] : std::log1p(std::exp(a[i]));
        break;
      case SCALE:
        for (size_t i = 0; i < out.size(); i++) out[i] = a[i] * op.scale;
        break;
      case FLATTEN: {  // square-major [n][C] -> ONNX flatten order [C][n]
        const int ch = t_[op.a].size;
        for (int s = 0; s < n_; s++)
          for (int c = 0; c < ch; c++) out[size_t(c) * n_ + s] = a[size_t(s) * ch + c];
        break;
      }
    }
  }
  std::memcpy(policy, t_[outPolicy_].data.data(), sizeof(float) * actions_);
  std::memcpy(wdl, t_[outWdl_].data.data(), sizeof(float) * 3);
  *movesLeft = outMl_ >= 0 ? t_[outMl_].data[0] : 0.0f;
  return true;
}

}  // namespace pkw
