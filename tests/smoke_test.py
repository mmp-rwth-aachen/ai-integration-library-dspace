"""
smoke_test.py -- fast, data-free check of the Python (Stage 1) pipeline.

Generates synthetic checkpoints for all five families, exports the contract for each, and
asserts the three artifacts exist with the expected shapes. Runnable directly (exit code 0 on
success) and as a pytest test. Does NOT require MATLAB.

    python tests/smoke_test.py         # or:  pytest tests/smoke_test.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "python"))

import numpy as np                       # noqa: E402
import scipy.io as sio                   # noqa: E402
from models import EXAMPLE_ARCH          # noqa: E402
import make_synthetic_examples as mk     # noqa: E402
from export import export_checkpoint     # noqa: E402

NF, W = 5, 20


def test_full_python_pipeline():
    with tempfile.TemporaryDirectory() as tmp:
        ck_dir = os.path.join(tmp, "checkpoints")
        ex_dir = os.path.join(tmp, "exported")
        for fam in EXAMPLE_ARCH:
            mk.make_one(fam, ck_dir)

        for fam in EXAMPLE_ARCH:
            ck = os.path.join(ck_dir, f"{fam}_synthetic.pt")
            info = export_checkpoint(ck, ex_dir, name=fam)

            traced = os.path.join(ex_dir, f"{fam}_traced.pt")
            onnx = os.path.join(ex_dir, f"{fam}.onnx")
            ref = os.path.join(ex_dir, f"{fam}_ref.mat")
            assert os.path.getsize(traced) > 0, f"{fam}: missing/empty traced.pt"
            assert os.path.getsize(onnx) > 0, f"{fam}: missing/empty onnx"
            assert os.path.getsize(ref) > 0, f"{fam}: missing/empty ref.mat"
            assert info["traced"].startswith("ok"), f"{fam}: trace failed ({info['traced']})"
            assert info["onnx"] == "ok", f"{fam}: onnx export failed ({info['onnx']})"

            r = sio.loadmat(ref)
            assert r["x_example"].shape == (W, NF), f"{fam}: x_example shape {r['x_example'].shape}"
            assert r["y_example_seq"].reshape(-1).shape == (W,), f"{fam}: y_example_seq shape"
            assert np.isfinite(r["x_example"]).all(), f"{fam}: non-finite x_example"
        print("SMOKE TEST PASSED for families:", ", ".join(EXAMPLE_ARCH))


if __name__ == "__main__":
    test_full_python_pipeline()
