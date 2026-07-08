"""
make_synthetic_examples.py -- generate runnable, data-free example checkpoints.

Instantiates each of the five reference architectures (see models.py) with REPRESENTATIVE
topology sizes and RANDOM (untrained) weights, then saves each as a rich checkpoint in the
format `export.py` / `nn2simulink.m` expect.

Why synthetic: this repository publishes a *conversion methodology and tooling*, not the
proprietary battery dataset or the models trained on it. Random-weight checkpoints exercise
every code path -- import routing, custom-layer detection, codegen -- with byte-for-byte
zero proprietary content. A converted synthetic net is numerically faithful to its PyTorch
source (the import-fidelity gate still passes ~1e-6); only the *accuracy-vs-measured* gate is
meaningless, because there is no trained behaviour to be accurate about.

Run:
    python make_synthetic_examples.py [--out ../examples/checkpoints]
"""
from __future__ import annotations
import argparse
import os
import torch

from models import build_from_ckpt, EXAMPLE_ARCH

NUM_FEATURES = 5
WINDOW = 20
# Descriptive names for the modelling problem the examples illustrate (battery core-temperature
# estimation). These are labels, not data.
FEATURE_NAMES = ["Current", "Voltage", "Outer_temp", "SOC", "Ambient_temp_c"]


def make_one(family: str, out_dir: str) -> str:
    arch = dict(EXAMPLE_ARCH[family])
    dropout_rate = arch.pop("dropout_rate")
    params = {"model_family": family, "arch": arch, "dropout_rate": dropout_rate}
    stub = {"params": params, "model_state_dict": {}}  # build_from_ckpt only reads params
    torch.manual_seed(abs(hash(family)) % (2 ** 31))
    model, _ = build_from_ckpt(stub, NUM_FEATURES, WINDOW)
    model.eval()

    ckpt = {
        "model_state_dict": model.state_dict(),
        "params": params,
        "num_features": NUM_FEATURES,
        "window_size": WINDOW,
        "feature_names": FEATURE_NAMES,
        "note": "SYNTHETIC random-weight checkpoint for pipeline demonstration only; "
                "NOT a trained model and contains no proprietary data.",
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{family}_synthetic.pt")
    torch.save(ckpt, path)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"[{family:16s}] {nparam:6d} params  ->  {path}")
    return path


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.abspath(os.path.join(here, "..", "examples", "checkpoints"))
    ap = argparse.ArgumentParser(description="Generate synthetic example checkpoints.")
    ap.add_argument("--out", default=default_out, help="output directory for the .pt files")
    a = ap.parse_args()
    for fam in EXAMPLE_ARCH:
        make_one(fam, a.out)
    print("DONE")


if __name__ == "__main__":
    main()
