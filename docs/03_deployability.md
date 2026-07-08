# Deployability — why import fidelity is not enough

This is the heart of the contribution. The official importers are built to reproduce a
network's *numbers*; they are not built to guarantee the result **code-generates** to an
embedded target. Two systemic problems arise, both of which pass the import-fidelity gate and
fail code generation.

## The two systemic problems

1. **Auto-generated "custom layers."** When an importer meets a PyTorch/ONNX operation it
   cannot map to a standard MATLAB layer, it wraps it in an auto-generated custom-layer class.
   These layers (a) frequently **do not code-generate** to a generic target, and (b) make the
   saved network **non-portable** — it will not even reload in a fresh MATLAB session without
   the auto-generated class files.
2. **Code-generation-incompatible configuration.** Even a *standard* layer can be configured in
   a way the embedded C generator rejects — the classic case being a `gruLayer` imported with
   `HasStateInputs = true`.

The rebuild eliminates both: only standard, code-generation-supported layers, configured the
embedded-friendly way, with a proper input layer — weights transferred from the faithful
import, and the rebuild **validated back against that import** to ~1e-6.

## What each reference family does

| Family | Import route | What the import produces | Why it can't deploy as-is | Resolution |
|---|---|---|---|---|
| **TCN** | PyTorch | ATEN custom layers (permute + causal-trim), **no input layer** | ATEN layers don't code-generate | native rebuild → proven clean C |
| **cnn1d** | PyTorch | same ATEN pattern | same | native rebuild (mechanically identical to TCN) |
| **GRU** | ONNX | built-in `gruLayer` wrapped in helper layers, `HasStateInputs=true` | codegen rejects stateful-input GRU | rebuild with `gruLayer('HasStateInputs',false)` |
| **cnn_gru** | ONNX | conv front-end + the same GRU issue | same | same rebuild + conv stage |
| **tiny_transformer** | ONNX (legacy) | custom encoder layer, batch-1 only | custom layer doesn't code-generate | upstream refactor to `selfAttentionLayer`, or a native attention rebuild |

> Every one of these imported to ~1e-6 fidelity. That is the point: fidelity was never the
> problem — **deployability** was.

## The rebuild is per-family, written once

The rebuild is **not** per-checkpoint busywork. For a given family, the rebuild function is
written once and then applies to every future trained checkpoint of that family (the
architecture sizes come from the checkpoint; only the weights differ). There are three
reusable patterns:

- **conv-family** (TCN, cnn1d): rebuild with built-in `convolution1dLayer` (causal padding via
  left-only `Padding`), `batchNormalizationLayer`, `reluLayer`, `additionLayer`, and a
  `sequenceInputLayer`; transfer conv/BN weights from the import. Template:
  `matlab/rebuild_templates/rebuild_tcn_native.m`.
- **GRU-family** (GRU, cnn_gru): the ONNX import already has a `sequenceInputLayer` and a
  built-in `gruLayer`; rebuild with `gruLayer(...,'HasStateInputs',false)` (zero initial state
  = standard inference) and carry the pre-formatted GRU weights over.
- **attention** (transformer): rebuild the encoder from built-in `selfAttentionLayer` +
  `layerNormalizationLayer` + fully-connected layers, or make a small upstream model change so
  it imports to `selfAttentionLayer` directly. This is the one genuinely open case.

See `references/rebuild-templates.md` (in the skill) for the layer-by-layer recipe of each
pattern, and `matlab/rebuild_templates/` for the code template.

## The deployability gate

After any rebuild, prove deployability mechanically — do not eyeball it:

1. **Fresh-session reload.** The net's `.mat` must `load` in a clean MATLAB session with no
   auto-generated class files on the path. (Import-route nets typically fail this; rebuilt nets
   pass.)
2. **Import fidelity.** `max|rebuilt − import| < 1e-4` on the reference input.
3. **Codegen + zero external includes.** `matlab/codegen_check.m` generates C with
   `DLTargetLibrary='none'` and asserts no cuDNN / oneDNN / MKL-DNN / BLAS / ARM-Compute
   includes appear. See `05_codegen.md`.

A network that clears all three is embeddable.
