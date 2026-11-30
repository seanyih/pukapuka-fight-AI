// Small CPU inference engine for the policy/value network (.pkn files made by
// web/tools/onnx2pkn.py).  Batch 1, float32, no dependencies; written so that the compiler
// can vectorise the inner loops (WebAssembly SIMD, SSE/NEON on native builds).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pkw {

class Net {
 public:
  // Parses a .pkn buffer.  Returns false and sets `error` on failure.
  bool load(const uint8_t* data, size_t size, std::string* error);
  bool loaded() const { return loaded_; }
  int cols() const { return cols_; }
  int rows() const { return rows_; }
  int planes() const { return planes_; }
  int actions() const { return actions_; }

  // planes: [planes, rows, cols] (NCHW, as pk::nn::encode writes it).
  // policy: [actions] logits; wdl: [3] logits; returns false if not loaded.
  bool forward(const float* planes, float* policy, float* wdl, float* movesLeft);

 private:
  struct Tensor {
    int kind = 0;   // 0 spatial (stored square-major: [n][channels]), 1 flat
    int size = 0;   // channels (spatial) or length (flat)
    std::vector<float> data;
  };
  struct Op {
    int type = 0;
    int a = 0, b = 0, out = 0;
    int cin = 0, cout = 0, k = 0;
    std::vector<float> w, bias;  // conv: [k*k][cin][cout]; gemm: [nout][nin]
    float scale = 1;
  };
  void conv(const Op& op);
  void gemm(const Op& op);

  bool loaded_ = false;
  int cols_ = 0, rows_ = 0, n_ = 0, planes_ = 0, actions_ = 0;
  std::vector<Tensor> t_;
  std::vector<Op> ops_;
  int outPolicy_ = -1, outWdl_ = -1, outMl_ = -1;
  std::vector<int> nb_;  // [n][9] neighbour square for each 3x3 tap, -1 = padding
};

}  // namespace pkw
