# MATLAB importer capabilities by release

The auto-router (`import_network_auto.m`) makes exact per-release capability *mostly moot* — it
selects whatever route reproduces the reference. This table is for planning and for writing
related-work sections, not for hardcoding routes.

## Verified environment for this repository

- **MATLAB R2025b Update 5** (Update 5 is required — the ONNX converter MEX was
  binary-incompatible in earlier R2025b updates: error 127, protobuf mismatch).
- Deep Learning Toolbox Converter for **PyTorch** Model Format 25.2.2.
- Deep Learning Toolbox Converter for **ONNX** Model Format 25.2.8.
- MATLAB/Simulink/Embedded Coder 25.2, MinGW-w64 C/C++.

## Capability picture

| Capability | Status | Notes |
|---|---|---|
| Generic C for DL in Simulink (`TargetLibrary='none'`) | since R2021a | weights compiled in / written to data files |
| `importNetworkFromPyTorch` (TorchScript trace) | R2022b+ | ATEN/unsupported ops → custom layers or placeholders |
| `importNetworkFromONNX` (opsets 6–20) | mature | `GenerateCoderFiles` (codegen-ready custom layers) default-on since R2025a |
| ONNX custom-layer code generation | R2025a+ | the ONNX reroute for otherwise-unsupported ops |
| PyTorch `torch.export` / ExportedProgram (`.pt2`) import | **R2026a** | not in R2025b; reported to give better results than traced models |
| PyTorch **ExportedProgram Simulink block** + Coder Support Package for PyTorch/LiteRT | **R2026a** | a competing *direct* path (see below) |

## ⚠️ One discrepancy to resolve in-product

Public version-history text can be read as saying native `torch.nn.GRU`/`nn.LSTM` →
built-in `gruLayer`/`lstmLayer` import landed in **R2025a**. In our **R2025b Update 5**
environment, `importNetworkFromPyTorch` did **not** yield a built-in `gruLayer` for our
`nn.GRU`, which is why the GRU families take the **ONNX route**. Before making a version claim in
a paper, verify traced-`nn.GRU` import behaviour directly in your installed release. The
auto-router already handles either outcome — this only affects prose.

## Positioning against R2026a

R2026a's ExportedProgram block is a direct PyTorch→C path, but it does **not** diagnose or
repair codegen-breaking custom layers, does not validate against a PyTorch reference, and does
not document a real-time endpoint. Treat it as a **fourth route** the validation-driven router
can adopt (add a `try` block that ends in the same gate), not as a replacement for the
deployability method. Open items to confirm in-product: whether the ExportedProgram block
supports fully library-free codegen and real-time targets, and whether the GRU
`HasStateInputs=true` codegen limitation persists.
