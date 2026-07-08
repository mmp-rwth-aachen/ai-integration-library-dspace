# Import routing — choose the importer by validation

MATLAB offers two importers with different, evolving layer coverage:
`importNetworkFromPyTorch` (reads TorchScript) and `importNetworkFromONNX` (reads ONNX). A
given model may import cleanly through one, badly through the other, or land as auto-generated
custom layers in both. **Hardcoding "family X uses importer Y" is brittle** — it breaks the
moment a MATLAB release changes what each importer supports.

## The idea

Import through a route, run the network on the fixed reference input, and **accept the route
only if it reproduces the reference output within tolerance**. The reference output is the
arbiter. `matlab/import_network_auto.m` implements exactly this:

```
try importNetworkFromPyTorch(traced)
    y = predict(net, dlarray(x_example,'UUU'))
    if max|y - y_ref| < tol  ->  route = "pytorch",  inputFmt = "UUU"
else try importNetworkFromONNX(onnx)
    strip VerifyBatchSizeLayer; initialise
    y = predict(net, dlarray(x_example, fmt))
    if max|y - y_ref| < tol  ->  route = "onnx",  inputFmt = "CBT" | "UUU"
else  route = "unsupported"
```

## Why this is the right design

- **Version-robust.** When a MATLAB release starts importing a construct on the PyTorch branch
  (for example, native `torch.nn.GRU`/`nn.LSTM` conversion maturing across releases, or the
  R2026a `torch.export`/ExportedProgram path), that branch simply *starts passing* the gate —
  no change to this code. See `references/version-matrix.md` in the skill for the per-release
  picture and the one discrepancy we flag.
- **Honest.** The gate measures numerical equivalence to the source, so a route that silently
  changes the math is rejected rather than shipped.
- **Composable.** Adding a new route (e.g. a future exporter) is one more `try` block that ends
  in the same gate.

## Route mechanics that matter

### PyTorch route (TorchScript)
The net often imports **uninitialised and without an input layer**. Feed it a **`'UUU'`
(unlabelled/U-labelled) dlarray in PyTorch dimension order `[B, T, C]`**, then `initialize`.
A traced model with a leading `permute` typically rejects both fully-labelled formats
(`'CBT'`, …) and unformatted arrays — only the explicit `'U'`-labelled array works.

### ONNX route
A fixed-batch (=1) export leaves a **`VerifyBatchSizeLayer`**; remove it and reconnect its
neighbours. Then the first layer decides the format:
- a **`SequenceInputLayer`** ⇒ feed **`'CBT'`** `[C, B, T]` (recurrent / sequence nets);
- a generic input layer ⇒ feed **`'UUU'`**.
Initialise with no example for a `SequenceInputLayer`, or with the example for a generic layer.

## What the gate does *not* prove

Passing this gate means the imported MATLAB network is numerically faithful to the PyTorch
model. It does **not** mean the network can generate embeddable code — a net can be faithful to
~1e-6 and still carry ATEN/custom layers or a stateful-input configuration that fails code
generation. Deployability is a **separate** gate; see `03_deployability.md` and
`05_codegen.md`.
