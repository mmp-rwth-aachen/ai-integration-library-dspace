"""
export_template.py -- minimal, standalone template for producing the export contract from an
ARBITRARY PyTorch model (i.e. one that is NOT one of this repo's reference families).

Copy this file, replace `build_your_model()` with your own nn.Module construction + weight
loading, and run it. It writes the same three artifacts the MATLAB side consumes:

    <name>_traced.pt   TorchScript trace  -> importNetworkFromPyTorch
    <name>.onnx        ONNX (opset 17, fixed batch=1, dynamo=False) -> importNetworkFromONNX
    <name>_ref.mat     fixed reference input + output -> validation gate / route arbiter

Keep the I/O contract: input [batch, window, num_features], output [batch, window]
(sequence-to-sequence; the deployed scalar is the last step). If your model differs, adjust the
example tensor shape and the reference fields consistently -- and mirror the change on the
MATLAB side.
"""
import os
import numpy as np
import scipy.io as sio
import torch

# ---- EDIT THIS: build and load your model ----------------------------------------------
NUM_FEATURES = 5
WINDOW = 20
NAME = "mymodel"
OUT_DIR = "."


def build_your_model():
    """Return your trained model in eval() mode.

    Example:
        from my_project.models import MyNet
        model = MyNet(...)
        ckpt = torch.load("path/to/checkpoint.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        return model.eval()
    """
    raise NotImplementedError("Replace build_your_model() with your own model construction.")
# ----------------------------------------------------------------------------------------


def export(model, name=NAME, out_dir=OUT_DIR, nf=NUM_FEATURES, w=WINDOW):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    torch.manual_seed(0)                       # fixed, reproducible reference
    x = torch.randn(1, w, nf)
    with torch.no_grad():
        y = model(x)

    tp = os.path.join(out_dir, f"{name}_traced.pt")
    try:
        torch.jit.trace(model, x).save(tp)
    except Exception:
        torch.jit.trace(model, x, check_trace=False).save(tp)  # e.g. TransformerEncoder

    op = os.path.join(out_dir, f"{name}.onnx")
    torch.onnx.export(model, x, op, input_names=["window"], output_names=["seq_out"],
                      opset_version=17, dynamo=False)           # dynamo=False on purpose

    sio.savemat(os.path.join(out_dir, f"{name}_ref.mat"), {
        "x_example": x.squeeze(0).numpy().astype(np.float32),          # [W x NF]
        "y_example_seq": y.squeeze(0).detach().numpy().astype(np.float32),  # [W]
        "y_example_last": np.float32(y[0, -1].item()),
        "family": name, "num_features": np.int32(nf), "window": np.int32(w),
    })
    print(f"wrote {name}_traced.pt, {name}.onnx, {name}_ref.mat to {out_dir}")


if __name__ == "__main__":
    export(build_your_model())
