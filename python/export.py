"""
export.py -- Stage 1 of the PyTorch -> Simulink pipeline: produce the *export contract*.

The MATLAB side of this tool never reads a raw training checkpoint (a Python pickle of
weights it cannot interpret). It consumes three neutral artifacts -- the "export contract" --
that ANY framework capable of TorchScript/ONNX export can produce:

    <name>_traced.pt   TorchScript trace   -> importNetworkFromPyTorch
    <name>.onnx        ONNX graph (opset 17, fixed batch = 1) -> importNetworkFromONNX
    <name>_ref.mat     example input + reference output -> validation gate / route arbiter

`<name>_ref.mat` contains:
    x_example      [window x num_features] single   the example input
    y_example_seq  [window] single                  the framework's output on x_example
    y_example_last scalar single                    last-step output (the deployed scalar)
    family / num_features / window                   metadata read by the MATLAB orchestrator

Producing both a trace AND an ONNX graph, plus a reference output, is what lets the MATLAB
importer choose the correct route *by measurement* (see docs/02_import_routing.md) instead of
by a hardcoded per-model rule.

Usage
-----
    python export.py --ckpt <checkpoint.pt> [--out <dir>] [--name <basename>]

`--ckpt` expects a rich checkpoint (dict with model_state_dict + params.arch), the format
written by make_synthetic_examples.py. To export your OWN model, replace `build_from_ckpt`
below with your instantiation, keep the three output artifacts identical, and the rest of the
pipeline is unchanged.
"""
from __future__ import annotations
import argparse
import os
import numpy as np
import scipy.io as sio
import torch

from models import build_from_ckpt

DEFAULT_NF, DEFAULT_W = 5, 20


def export_checkpoint(ckpt_path: str, out_dir: str, name: str | None = None) -> dict:
    """Rebuild the model from a checkpoint and write the three export-contract artifacts."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    nf = int(ckpt.get("num_features", DEFAULT_NF)) if isinstance(ckpt, dict) else DEFAULT_NF
    w = int(ckpt.get("window_size", DEFAULT_W)) if isinstance(ckpt, dict) else DEFAULT_W

    model, fam = build_from_ckpt(ckpt, nf, w)
    model.load_state_dict(sd, strict=False)
    model.eval()
    name = name or fam
    os.makedirs(out_dir, exist_ok=True)

    # deterministic example input -> reproducible reference for the validation gate
    torch.manual_seed(0)
    x = torch.randn(1, w, nf)
    with torch.no_grad():
        y = model(x)

    # --- TorchScript trace (importNetworkFromPyTorch) ---
    tp = os.path.join(out_dir, f"{name}_traced.pt")
    try:
        torch.jit.trace(model, x).save(tp)
        traced = "ok"
    except Exception:
        # some modules (e.g. TransformerEncoder) fail the flaky trace sanity check but
        # trace correctly; retry without it.
        try:
            torch.jit.trace(model, x, check_trace=False).save(tp)
            traced = "ok_nocheck"
        except Exception as e:
            traced = f"FAIL_{type(e).__name__}"

    # --- ONNX (importNetworkFromONNX). Fixed batch = 1; the MATLAB importer strips the
    #     VerifyBatchSizeLayer and initialises. dynamo=False keeps a legacy-importer-friendly graph. ---
    op = os.path.join(out_dir, f"{name}.onnx")
    try:
        torch.onnx.export(model, x, op, input_names=["window"], output_names=["seq_out"],
                          opset_version=17, dynamo=False)
        onnx_s = "ok"
    except Exception as e:
        onnx_s = f"FAIL_{type(e).__name__}"

    # --- reference .mat (validation gate / route arbiter) ---
    sio.savemat(os.path.join(out_dir, f"{name}_ref.mat"), {
        "x_example": x.squeeze(0).numpy().astype(np.float32),
        "y_example_seq": y.squeeze(0).detach().numpy().astype(np.float32),
        "y_example_last": np.float32(y[0, -1].item()),
        "family": fam, "num_features": np.int32(nf), "window": np.int32(w),
    })

    nparam = sum(p.numel() for p in model.parameters())
    # machine-parseable summary consumed by nn2simulink.m:
    print(f"EXPORT_NAME={name}")
    print(f"EXPORT_FAMILY={fam}")
    print(f"EXPORT_PARAMS={nparam}")
    print(f"EXPORT_NF={nf}")
    print(f"EXPORT_W={w}")
    print(f"EXPORT_TRACED={traced}")
    print(f"EXPORT_ONNX={onnx_s}")
    print("EXPORT_OK")
    return {"name": name, "family": fam, "params": nparam, "nf": nf, "w": w,
            "traced": traced, "onnx": onnx_s}


def main():
    ap = argparse.ArgumentParser(description="Export a PyTorch checkpoint to the Simulink import contract.")
    ap.add_argument("--ckpt", required=True, help="path to a rich checkpoint (.pt)")
    ap.add_argument("--out", default=None, help="output directory (default: alongside the checkpoint)")
    ap.add_argument("--name", default=None, help="artifact base name (default: model family)")
    a = ap.parse_args()
    out = a.out or os.path.dirname(os.path.abspath(a.ckpt))
    export_checkpoint(a.ckpt, out, a.name)
    print("DONE")


if __name__ == "__main__":
    main()
