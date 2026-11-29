"""Export a checkpoint to ONNX (for the web / PC front ends).

    pk-export --checkpoint runs/4x3/checkpoints/latest.pt --out model_4x3.onnx [--fp16]

Inputs:  planes        float32 [batch, 19, rows, cols]   (docs/encoding.md)
Outputs: policy_logits float32 [batch, 11*rows*cols]
         wdl_logits    float32 [batch, 3]   (win, draw, loss for the side to move)
         value         float32 [batch]      (P(win) - P(loss))
         moves_left    float32 [batch]      (expected plies to the end of the game)
A <name>.json with the metadata is written next to the model.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from . import core
from .checkpoint import load_model
from .config import Config
from .model import PVNet, count_parameters


class _Wrapper(torch.nn.Module):
    def __init__(self, m: PVNet):
        super().__init__()
        self.m = m

    def forward(self, planes):
        p, w, ml = self.m(planes)
        pr = torch.softmax(w, dim=1)
        return p, w, pr[:, 0] - pr[:, 2], ml


def export_onnx(model: PVNet, cfg: Config, path: Path, fp16: bool = False, verify: bool = True) -> Path:
    model = copy.deepcopy(model).cpu().eval()  # never move the caller's (training) model
    w = _Wrapper(model).eval()
    dummy = torch.zeros(1, core.NUM_PLANES, cfg.rows, cfg.cols)
    kwargs = dict(input_names=["planes"], output_names=["policy_logits", "wdl_logits", "value", "moves_left"],
                  dynamic_axes={"planes": {0: "batch"}, "policy_logits": {0: "batch"}, "wdl_logits": {0: "batch"},
                                "value": {0: "batch"}, "moves_left": {0: "batch"}},
                  opset_version=17)
    try:
        torch.onnx.export(w, (dummy,), str(path), dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(w, (dummy,), str(path), **kwargs)
    if fp16:
        import onnx
        from onnx import numpy_helper
        mdl = onnx.load(str(path))
        for init in mdl.graph.initializer:  # weights only; activations stay fp32 for portability
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float32:
                init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16).astype(np.float32), init.name))
        onnx.save(mdl, str(path))
    meta = {
        "format": "pukapuka-pvnet-2",
        "board": cfg.board, "cols": cfg.cols, "rows": cfg.rows,
        "planes": core.NUM_PLANES, "actions": core.num_actions(cfg.cols, cfg.rows),
        "encoding": "docs/encoding.md (canonical frame, 19 planes, action = from*8+dir | 8n + hand*n + to)",
        "outputs": ["policy_logits", "wdl_logits", "value", "moves_left"],
        "parameters": count_parameters(model), "model": cfg.model.__dict__,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    if verify:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            x = np.stack([core.encode(core.Position.initial(cfg.cols, cfg.rows))]).astype(np.float32)
            got = sess.run(None, {"planes": x})
            with torch.no_grad():
                ref = w(torch.from_numpy(x))
            err = max(float(np.abs(g - r.numpy()).max()) for g, r in zip(got, ref))
            if err > (1e-2 if fp16 else 1e-4):
                raise RuntimeError(f"ONNX output mismatch: {err}")
        except ImportError:
            pass
    return path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true", help="round weights to fp16 precision")
    args = ap.parse_args(argv)
    model, cfg = load_model(args.checkpoint, "cpu")
    p = export_onnx(model, cfg, Path(args.out), args.fp16)
    print(f"wrote {p} and {p.with_suffix('.json')}")


if __name__ == "__main__":
    main()
