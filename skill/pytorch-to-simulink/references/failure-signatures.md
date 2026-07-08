# Failure-signature catalogue

This is the skill's copy of the diagnostic table. The canonical, fuller version with an
environment section is `docs/troubleshooting.md`. Use this when triaging a stuck conversion.

## First question: which gate failed?

- **Import-fidelity gate** fails → *import* problem: wrong route, wrong input format, or an
  unsupported operator. Fix the import.
- **Import passes but codegen / fresh-reload** fails → *deployability* problem: a codegen-hostile
  layer or configuration. Rebuild from built-in layers.

Keeping these separate is the method.

## Import stage

| Signature | Cause | Fix |
|---|---|---|
| PyTorch import: uninitialised net, **no input layer** | traced `permute`/slicing → ATEN custom layers | feed `dlarray(x,'UUU')` `[B T C]`, `initialize`; rebuild for deployment |
| `predict` rejects `'CBT'` **and** unformatted arrays | ATEN `permute` layer | use explicit `'U'`-labelled dlarray in PyTorch order |
| extra **`VerifyBatchSizeLayer`** after ONNX import | fixed batch = 1 export | remove + reconnect neighbours before `initialize` |
| ONNX net won't initialise without an example | first layer is a generic input layer | `initialize(net, dlExample)` |
| `importNetworkFromONNX` fails on dynamo ONNX | unsupported IR version / external-data layout | export with `dynamo=False` |
| both routes miss tolerance → `unsupported` | no importer reproduces the reference | `analyzeNetwork`; upstream change or custom-layer rebuild |
| saved net won't reload in a fresh session | depends on auto-generated custom-layer classes | rebuild from built-in layers |

## Codegen stage

| Signature | Cause | Fix |
|---|---|---|
| *"…not supported when 'HasStateInputs'/'HasStateOutputs' is true"* | ONNX GRU with state inputs | `gruLayer(...,'HasStateInputs',false)` |
| codegen fails on ATEN/custom layer | no codegen support | native built-in-layer rebuild |
| codegen fails on transformer encoder | custom attention layer, batch-1 | `selfAttentionLayer`+layerNorm+FC, or upstream change |
| generated C includes cuDNN/oneDNN/MKL-DNN/BLAS | wrong DL target | `DLTargetLibrary='none'` |
| missing DL library interface error | support package absent | install "MATLAB Coder Interface for Deep Learning Libraries" |
| ONNX MEX error 127 (early R2025b) | protobuf-incompatible converter MEX | update to R2025b Update 5+ |

## Benign warnings (ignore)

- GRU ONNX export "batch_size other than 1" — we export at batch = 1 by design.
- `enable_nested_tensor` from `TransformerEncoder` — construction note.
- Legacy ONNX exporter deprecation — intentional (`dynamo=False`).
