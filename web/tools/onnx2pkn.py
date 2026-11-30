"""Convert an exported policy/value network (best.onnx) to the web engine's .pkn format.

    python web/tools/onnx2pkn.py runs/4x3/onnx/best.onnx web/models/4x3.pkn

The .pkn file is a flat list of operations that web/wasm/net.cpp executes:

    header   "PKN1", u32 version, u32 cols, rows, planes, actions, numTensors, numOps
    tensors  numTensors x (u32 kind [0 spatial, 1 flat], u32 size [channels | length])
    ops      numOps x (u32 type, u32 params..., f32 weights...)
    outputs  u32 policy, wdl, movesLeft (tensor ids, 0xFFFFFFFF = absent)

Tensor 0 is the input planes (spatial, `planes` channels).  Only the nodes needed for
policy_logits, wdl_logits and moves_left are converted; `value` is derived from the WDL
logits by the engine.  BatchNormalization is folded into the preceding convolution.

Needs: numpy, onnx.  --dump-reference (needs onnxruntime) writes onnxruntime outputs for
random inputs, which web/tests/check_engine.mjs compares with the WebAssembly engine.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

OP_CONV, OP_ADD, OP_RELU, OP_FLATTEN, OP_GEMM, OP_SOFTPLUS, OP_SCALE = 1, 2, 3, 4, 5, 6, 7
NONE = 0xFFFFFFFF
OUTPUTS = ("policy_logits", "wdl_logits", "moves_left")


class Converter:
    def __init__(self, model):
        from onnx import numpy_helper
        self.g = model.graph
        self.consts = {i.name: numpy_helper.to_array(i) for i in self.g.initializer}
        for n in self.g.node:
            if n.op_type == "Constant":
                self.consts[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        self.producer = {o: n for n in self.g.node for o in n.output}
        self.tensors: list[tuple[int, int]] = []   # (kind, size)
        self.ids: dict[str, int] = {}
        self.ops: list[bytes] = []
        inp = self.g.input[0]
        dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        self.planes, self.rows, self.cols = dims[1], dims[2], dims[3]
        self.ids[inp.name] = self.new_tensor(0, self.planes)

    def new_tensor(self, kind: int, size: int) -> int:
        self.tensors.append((kind, size))
        return len(self.tensors) - 1

    def attr(self, node, name, default=None):
        from onnx import helper
        for a in node.attribute:
            if a.name == name:
                return helper.get_attribute_value(a)
        return default

    def emit(self, *words, floats=None):
        b = struct.pack(f"<{len(words)}I", *words)
        for f in floats or []:
            f = np.ascontiguousarray(f, dtype="<f4").ravel()
            b += f.tobytes()
        self.ops.append(b)

    def tensor(self, name: str) -> int:
        """Id of the tensor `name`, converting its producer (recursively) on first use."""
        if name in self.ids:
            return self.ids[name]
        n = self.producer.get(name)
        if n is None:
            raise ValueError(f"unknown tensor {name}")
        op = n.op_type
        if op in ("Squeeze", "Unsqueeze", "Identity", "Reshape") or (op == "Flatten" and self.kind(n.input[0]) == 1):
            if op == "Reshape" and self.kind(n.input[0]) == 0:
                return self.flatten(n)
            self.ids[name] = self.tensor(n.input[0])
        elif op == "Flatten":
            if self.attr(n, "axis", 1) != 1:
                raise ValueError("Flatten with axis != 1")
            return self.flatten(n)
        elif op == "Conv":
            self.conv(n)
        elif op == "BatchNormalization":
            self.conv(self.producer[n.input[0]], bn=n)
            self.ids[name] = self.ids[n.input[0]]
        elif op == "Relu":
            a = self.tensor(n.input[0])
            out = self.new_tensor(*self.tensors[a])
            self.emit(OP_RELU, a, out)
            self.ids[name] = out
        elif op == "Add":
            if n.input[1] in self.consts or n.input[0] in self.consts:
                raise ValueError("Add with a constant is not supported")
            a, b = self.tensor(n.input[0]), self.tensor(n.input[1])
            out = self.new_tensor(*self.tensors[a])
            self.emit(OP_ADD, a, b, out)
            self.ids[name] = out
        elif op == "Gemm":
            self.gemm(n)
        elif op == "MatMul":
            raise ValueError("MatMul is not supported (export Linear layers as Gemm)")
        elif op == "Softplus":
            a = self.tensor(n.input[0])
            out = self.new_tensor(*self.tensors[a])
            self.emit(OP_SOFTPLUS, a, out)
            self.ids[name] = out
        elif op == "Mul":
            x, c = (n.input[0], n.input[1]) if n.input[1] in self.consts else (n.input[1], n.input[0])
            k = np.asarray(self.consts[c]).astype(np.float32).ravel()
            if k.size != 1:
                raise ValueError("Mul by a non-scalar constant is not supported")
            a = self.tensor(x)
            out = self.new_tensor(*self.tensors[a])
            self.emit(OP_SCALE, a, out, floats=[k])
            self.ids[name] = out
        else:
            raise ValueError(f"unsupported ONNX op {op} ({n.name})")
        return self.ids[name]

    def kind(self, name: str) -> int:
        return self.tensors[self.tensor(name)][0]

    def flatten(self, n) -> int:
        a = self.tensor(n.input[0])
        c = self.tensors[a][1]
        out = self.new_tensor(1, c * self.rows * self.cols)
        self.emit(OP_FLATTEN, a, out)
        self.ids[n.output[0]] = out
        return out

    def conv(self, n, bn=None):
        if n.output[0] in self.ids:
            return
        w = self.consts[n.input[1]].astype(np.float64)
        b = self.consts[n.input[2]].astype(np.float64) if len(n.input) > 2 else np.zeros(w.shape[0])
        k = w.shape[2]
        if w.shape[2] != w.shape[3] or k not in (1, 3) or self.attr(n, "group", 1) != 1:
            raise ValueError("only 1x1 / 3x3 convolutions with group=1 are supported")
        pads = self.attr(n, "pads", [0, 0, 0, 0])
        if list(self.attr(n, "strides", [1, 1])) != [1, 1] or list(pads) != [k // 2] * 4:
            raise ValueError("only stride 1, 'same' padding is supported")
        if bn is not None:
            scale, bias, mean, var = (self.consts[x].astype(np.float64) for x in bn.input[1:5])
            f = scale / np.sqrt(var + self.attr(bn, "epsilon", 1e-5))
            w = w * f[:, None, None, None]
            b = (b - mean) * f + bias
        a = self.tensor(n.input[0])
        cout, cin = w.shape[0], w.shape[1]
        if self.tensors[a] != (0, cin):
            raise ValueError("convolution input has the wrong shape")
        out = self.new_tensor(0, cout)
        self.emit(OP_CONV, a, out, cin, cout, k, floats=[w, b])
        self.ids[n.output[0]] = out

    def gemm(self, n):
        if self.attr(n, "transA", 0) or self.attr(n, "alpha", 1.0) != 1.0 or self.attr(n, "beta", 1.0) != 1.0:
            raise ValueError("Gemm with transA / alpha / beta is not supported")
        w = self.consts[n.input[1]].astype(np.float32)
        if not self.attr(n, "transB", 0):
            w = w.T
        nout, nin = w.shape
        b = self.consts[n.input[2]].astype(np.float32).ravel() if len(n.input) > 2 else np.zeros(nout, np.float32)
        a = self.tensor(n.input[0])
        if self.tensors[a] != (1, nin):
            raise ValueError(f"Gemm input has the wrong shape {self.tensors[a]} vs {nin}")
        out = self.new_tensor(1, nout)
        self.emit(OP_GEMM, a, out, nin, nout, floats=[w, b])
        self.ids[n.output[0]] = out

    def run(self) -> bytes:
        names = {o.name for o in self.g.output}
        outs = [self.tensor(o) if o in names else NONE for o in OUTPUTS]
        if outs[0] == NONE or outs[1] == NONE:
            raise ValueError("the model needs policy_logits and wdl_logits outputs")
        actions = self.tensors[outs[0]][1]
        head = b"PKN1" + struct.pack("<7I", 1, self.cols, self.rows, self.planes, actions, len(self.tensors), len(self.ops))
        head += b"".join(struct.pack("<2I", k, s) for k, s in self.tensors)
        return head + b"".join(self.ops) + struct.pack("<3I", *outs)


def reference_inputs(cols: int, rows: int, planes: int, count: int = 16) -> np.ndarray:
    rng = np.random.default_rng(1)
    x = (rng.random((count, planes, rows, cols)) < 0.15).astype(np.float32)
    x[:, planes - 1] = 1.0
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--dump-reference", help="write reference outputs (JSON) for web/tests")
    args = ap.parse_args(argv)
    import onnx
    model = onnx.load(args.onnx)
    conv = Converter(model)
    data = conv.run()
    Path(args.out).write_bytes(data)
    meta_path = Path(args.onnx).with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta and (meta.get("cols"), meta.get("rows")) != (conv.cols, conv.rows):
        print("warning: json metadata does not match the ONNX input shape", file=sys.stderr)
    print(f"wrote {args.out}: {conv.cols}x{conv.rows}, {len(conv.ops)} ops, {len(data) / 1e6:.2f} MB")
    if args.dump_reference:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        x = reference_inputs(conv.cols, conv.rows, conv.planes)
        res = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"planes": x})))
        Path(args.dump_reference).write_text(json.dumps({
            "input": x.ravel().tolist(),
            "count": len(x),
            **{k: np.asarray(res[k]).ravel().tolist() for k in OUTPUTS if k in res},
        }))
        print(f"wrote {args.dump_reference}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
