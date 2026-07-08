# The export contract

MATLAB's network importers cannot read a raw training checkpoint — that is a Python pickle of
weights and metadata. They read **TorchScript** (`*_traced.pt`) or **ONNX** (`*.onnx`).
Turning a checkpoint into either requires instantiating the model and running a forward pass,
which only PyTorch can do. So the boundary between the two halves of the pipeline is a small,
neutral set of files we call the **export contract**.

## The three artifacts

For a model named `<name>`, Stage 1 (`python/export.py`) produces:

| File | Consumed by | Contents |
|---|---|---|
| `<name>_traced.pt` | `importNetworkFromPyTorch` | TorchScript trace of the model |
| `<name>.onnx` | `importNetworkFromONNX` | ONNX graph, opset 17, **fixed batch = 1** |
| `<name>_ref.mat` | the validation gate / route arbiter | `x_example` `[W×NF]`, `y_example_seq` `[W]`, `y_example_last`, and `family`/`num_features`/`window` |

Producing **both** a trace and an ONNX graph, **plus a reference output**, is deliberate: it is
what lets the MATLAB side decide which importer is correct *by measurement* (see
`02_import_routing.md`) instead of by a brittle per-model rule.

## Why a reference output, and why a fixed example

The reference (`x_example`, `y_example_seq`) is the source of truth. `export.py` seeds the RNG
(`torch.manual_seed(0)`) and draws a fixed random `x_example`, then records the model's output.
On the MATLAB side, every candidate import is run on `x_example` and accepted only if it
reproduces `y_example_seq` within tolerance. Because the example is fixed and deterministic,
the gate is reproducible run to run and machine to machine.

## The I/O contract the whole pipeline assumes

All reference models share one contract; keep it if you adapt the tool:

- **Input:** `[batch, window, num_features]` — time-major within a window of length `W`.
- **Output:** `[batch, window]` — sequence-to-sequence; the deployed scalar is the **last** step.
- **Sample rate:** one input vector per real-time step; the window is a rolling buffer.

## Producing the contract for your own model

`export.py` reads a *rich checkpoint* (a dict carrying `model_state_dict` and
`params.model_family` / `params.arch`) and rebuilds one of the five reference architectures in
`models.py`. To convert a different model, you have two clean options:

1. **Match the checkpoint format** — save your trained model as
   `{"model_state_dict": ..., "params": {"model_family": ..., "arch": {...}, "dropout_rate": ...},
   "num_features": N, "window_size": W}` and add your `nn.Module` to `models.py`'s
   `build_from_ckpt`.
2. **Bypass the checkpoint** — instantiate your `nn.Module` directly in a small script and call
   the same three export steps (`torch.jit.trace`, `torch.onnx.export`, save the reference
   `.mat`). Copy `export.py`'s `export_checkpoint` body as the template.

Either way, the **downstream MATLAB pipeline does not change** — it only ever sees the three
contract files. This is the intended generality boundary: you own the `nn.Module` rebuild;
the tool owns everything after the contract.

## Notes and known warnings (all benign)

- **Legacy ONNX exporter deprecation warning** — `export.py` passes `dynamo=False` on purpose.
  The legacy TorchScript-based ONNX exporter produces a graph the current MATLAB ONNX importer
  handles well; the newer dynamo exporter can emit an IR version / external-data layout MATLAB
  does not accept (see `troubleshooting.md`).
- **GRU "batch_size other than 1" warning** — harmless: we export at batch = 1 by design, and
  the MATLAB importer strips the resulting `VerifyBatchSizeLayer`.
- **`enable_nested_tensor` warning (transformer)** — a PyTorch construction note, not an error.
