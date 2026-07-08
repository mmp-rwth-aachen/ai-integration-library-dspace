# Troubleshooting — failure-signature catalogue

Each row is a signature we hit and its fix. This is the practical distillation of the
methodology: most of the work is recognising which wall you are at.

## Import stage

| Signature | Cause | Fix |
|---|---|---|
| `importNetworkFromPyTorch` returns an **uninitialised** net with **no input layer** | traced model with a leading `permute` / slicing → ATEN custom layers | feed `dlarray(x,'UUU')` in `[B T C]` order, then `initialize`; for deployment, rebuild with built-in layers + `sequenceInputLayer` (see `03_deployability.md`) |
| `predict` errors on a labelled format (`'CBT'`) **and** on an unformatted array | an ATEN `permute` layer accepts neither | use an explicit **`'U'`-labelled** dlarray in PyTorch dim order |
| ONNX import has an extra **`VerifyBatchSizeLayer`** | fixed-batch (=1) ONNX export | remove the layer and reconnect its neighbours before `initialize` (done in `import_network_auto.m`) |
| ONNX net won't `initialize` without an example | first layer is a generic input layer, not a `SequenceInputLayer` | `initialize(net, dlExample)`; `SequenceInputLayer` initialises with no example |
| `importNetworkFromONNX` fails on a **dynamo-exported** ONNX | newer exporter emits an IR version / external-data layout MATLAB doesn't accept | export with `dynamo=False` (legacy exporter); this repo's `export.py` already does |
| both routes miss the tolerance → `route = "unsupported"` | no importer reproduces the reference | inspect with `analyzeNetwork`; the model likely needs an upstream change or a custom-layer rebuild |
| saved import net **won't reload** in a fresh session | it depends on auto-generated custom-layer class files | rebuild from built-in layers (`03_deployability.md`); the fresh-reload test is a deployability gate |

## Code-generation stage

| Signature | Cause | Fix |
|---|---|---|
| codegen error: *"…not supported when 'HasStateInputs' or 'HasStateOutputs' is true"* | ONNX-imported `gruLayer` has `HasStateInputs=true` | rebuild with `gruLayer(...,'HasStateInputs',false)` (zero initial state = standard inference) |
| codegen fails on an **ATEN / custom** layer | auto-generated layer has no code-generation support | native rebuild with built-in layers (conv-family template) |
| codegen fails on the **transformer encoder** custom layer | custom attention layer, batch-1 only | rebuild with `selfAttentionLayer` + `layerNorm` + FC, or change the upstream model so it imports to `selfAttentionLayer` |
| generated C `#include`s **cuDNN/oneDNN/MKL-DNN/BLAS** | wrong deep-learning target | set `DLTargetLibrary='none'` (`coder.DeepLearningConfig('TargetLibrary','none')`); re-run `codegen_check.m` |
| codegen error mentioning a missing DL library interface | support package absent | install **"MATLAB Coder Interface for Deep Learning Libraries"** (needed even for `'none'`) |
| MEX/codegen error 127 on ONNX import (older R2025b) | the ONNX converter MEX was binary-incompatible in early R2025b updates (protobuf mismatch) | update to **R2025b Update 5+** |

## Environment / export stage

| Signature | Cause | Fix |
|---|---|---|
| `exist('importNetworkFromPyTorch')` returns 0 | converter support package not installed | Add-Ons → install "Deep Learning Toolbox Converter for PyTorch Model Format" (free) |
| GRU ONNX export warns "batch_size other than 1" | expected — we export at batch = 1 | ignore; the importer strips the batch-verify layer |
| `enable_nested_tensor` warning from `TransformerEncoder` | PyTorch construction note | ignore |
| Python export can't find `torch`/`scipy` | wrong interpreter | point `PYTORCH2SIMULINK_PYEXE` (or `nn2simulink`'s `'PyExe'`) at an env with `python/requirements.txt` installed |

## General method

When a network stalls, the question is always **which of the two gates it fails**:
- fails **import fidelity** → it's an *import* problem (wrong route, wrong format, unsupported op);
- passes import but fails **codegen / fresh-reload** → it's a *deployability* problem (custom
  layer, stateful-input config) → rebuild from built-in layers and re-validate.

Keeping those two questions separate is the whole method.
