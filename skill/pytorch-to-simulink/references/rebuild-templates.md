# Rebuild templates — three per-family recipes

When an import passes the fidelity gate but fails code generation, rebuild the network from
built-in, codegen-supported layers and transfer the weights. This is **per-family** work
(write once, reuse for every future checkpoint of that family), not per-checkpoint. There are
three patterns.

For each: build the built-in-layer graph, transfer weights from the faithful import (the
oracle), then **validate the rebuild against the oracle to <1e-4 on the reference input** and
run `codegen_check.m`. Always confirm the rebuilt net reloads in a fresh MATLAB session.

## 1. conv-family (TCN, CNN1D)

**Symptom:** `importNetworkFromPyTorch` lands ATEN custom layers (from `permute` and causal-trim
slicing) with no input layer.

**Rebuild:**
- `sequenceInputLayer(NF, 'Normalization','none')` as the input.
- Each temporal block: `convolution1dLayer(k, C, 'DilationFactor', d, 'Padding', [pad 0])` —
  **left-only padding** gives causal convolution (no right overhang to trim, so no Chomp
  needed) — then `reluLayer`, `batchNormalizationLayer`, repeated, with an `additionLayer(2)`
  residual (`convolution1dLayer(1, C)` on the skip path when channel count changes).
- Head: `convolution1dLayer(1, 1)`.
- Transfer conv weights/bias and BN scale/offset/mean/variance from the import. PyTorch conv
  weight tensors may need a permute/flip to match `convolution1dLayer` convention — validate
  after transfer.

Code template: `matlab/rebuild_templates/rebuild_tcn_native.m`. CNN1D is mechanically identical
(plain conv stack + FC head, no dilation/residual).

## 2. GRU-family (GRU, CNN_GRU)

**Symptom:** `importNetworkFromONNX` gives a built-in `gruLayer` wrapped in helper layers with
`HasStateInputs=true`, which codegen rejects.

**Rebuild:**
- `sequenceInputLayer(NF)` → (conv front-end for cnn_gru) → `gruLayer(H, 'HasStateInputs',
  false)` (default zero initial state = standard inference) → `fullyConnectedLayer(1)`.
- The GRU weights come pre-formatted from the ONNX import: copy `InputWeights`,
  `RecurrentWeights`, `Bias` straight across. Locate the output projection in the import (or the
  checkpoint's `fc.weight`/`fc.bias`).
- Deploy with a **Stateful Predict** block (one sample per step; the block carries hidden
  state).

This is the lowest-risk rebuild — mostly a configuration change plus a direct weight copy.

## 3. attention (tiny_transformer) — the open case

**Symptom:** `importNetworkFromPyTorch` rejects the model; dynamo ONNX is unsupported; only
legacy ONNX imports, and it produces a **custom encoder layer** that runs at batch = 1 only and
does not code-generate.

**Two ways forward:**
1. **Upstream refactor (preferred).** Rebuild the attention in PyTorch with standard
   `nn.MultiheadAttention` so it imports to MATLAB's built-in `selfAttentionLayer`, then it
   deploys like any feedforward net.
2. **Native attention rebuild.** Build the encoder from `selfAttentionLayer` +
   `layerNormalizationLayer` + `fullyConnectedLayer` (matching `norm_first`, `gelu`, the
   feed-forward multiplier), initialised from the imported weights.

Batch-1-only is *not* a problem for real-time inference (one window per step = batch 1), so the
custom layer is fine for desktop simulation; it is only the **codegen** of that layer that is
open. Defer this family until the conv- and GRU-families are done.

## The general rule

Every rebuild is: **built-in layers only + a proper input layer + the embedded-friendly
configuration (no state inputs) + weights transferred + validated back to the oracle.** That is
the entire recipe; the three patterns above just instantiate it per architecture shape.
