function net = rebuild_tcn_native(importedNet, arch, NF, W)
%REBUILD_TCN_NATIVE  Template: rebuild a TCN from built-in, codegen-supported layers.
%
%   net = REBUILD_TCN_NATIVE(IMPORTEDNET, ARCH, NF, W) constructs a dlnetwork that is
%   numerically equivalent to the imported TCN but uses ONLY built-in layers that MATLAB
%   Coder supports for TargetLibrary='none' -- and adds a sequenceInputLayer so it has a
%   proper input. Weights are transferred from IMPORTEDNET (the numerically-faithful oracle
%   produced by import_network_auto.m). The result passes codegen_check.m.
%
%   WHY THIS EXISTS (see docs/03_deployability.md): importNetworkFromPyTorch lands the TCN as
%   auto-generated ATEN custom layers (from the permute + the causal-trim "Chomp" slices) with
%   NO input layer. That net reproduces PyTorch to ~1e-6 but does NOT code-generate. This is
%   the "imports != deploys" gap. The fix is a per-FAMILY rebuild (written once, reused for
%   every future trained checkpoint of the family), not per-checkpoint work.
%
%   ---------------------------------------------------------------------------------------
%   THIS IS A REFERENCE TEMPLATE. It documents the exact rebuild pattern proven for the TCN
%   family (built-in Convolution1D + BatchNorm + ReLU + Addition + SequenceInputLayer, causal
%   padding, residual blocks). Adapt the weight-name mapping (marked TODO) to your imported
%   net's layer names -- run  analyzeNetwork(importedNet)  to see them. The three sibling
%   patterns (conv-family / GRU-family / attention) are described in
%   references/rebuild-templates.md.
%   ---------------------------------------------------------------------------------------
%
%   ARCH fields (from the checkpoint's params.arch): hidden_channels, num_levels, kernel_size.

hc = double(arch.hidden_channels);
nl = double(arch.num_levels);
ks = double(arch.kernel_size);

% ---- build the graph: sequenceInputLayer -> [causal residual blocks] -> 1x1 conv head ----
layers = sequenceInputLayer(NF, 'Name', 'in', 'Normalization', 'none');
lg = layerGraph(layers);
prev = 'in';
inCh = NF;
for i = 1:nl
    dil = 2^(i-1);
    pad = (ks - 1) * dil;                 % causal: left-pad only, trim the right overhang
    blk = i;
    % --- main path: (Conv -> causal-trim -> ReLU -> BN) x2 ---
    c1 = convolution1dLayer(ks, hc, 'DilationFactor', dil, 'Padding', [pad 0], ...
                            'Name', sprintf('b%d_c1', blk));
    c2 = convolution1dLayer(ks, hc, 'DilationFactor', dil, 'Padding', [pad 0], ...
                            'Name', sprintf('b%d_c2', blk));
    lg = addLayers(lg, [c1
                        reluLayer('Name', sprintf('b%d_r1', blk))
                        batchNormalizationLayer('Name', sprintf('b%d_bn1', blk))
                        c2
                        reluLayer('Name', sprintf('b%d_r2', blk))
                        batchNormalizationLayer('Name', sprintf('b%d_bn2', blk))]);
    lg = connectLayers(lg, prev, sprintf('b%d_c1', blk));
    % --- residual path: 1x1 conv if channel count changes, else identity ---
    addL = additionLayer(2, 'Name', sprintf('b%d_add', blk));
    lg = addLayers(lg, addL);
    lg = connectLayers(lg, sprintf('b%d_bn2', blk), sprintf('b%d_add/in1', blk));
    if inCh ~= hc
        lg = addLayers(lg, convolution1dLayer(1, hc, 'Name', sprintf('b%d_ds', blk)));
        lg = connectLayers(lg, prev, sprintf('b%d_ds', blk));
        lg = connectLayers(lg, sprintf('b%d_ds', blk), sprintf('b%d_add/in2', blk));
    else
        lg = connectLayers(lg, prev, sprintf('b%d_add/in2', blk));
    end
    lg = addLayers(lg, reluLayer('Name', sprintf('b%d_out', blk)));
    lg = connectLayers(lg, sprintf('b%d_add', blk), sprintf('b%d_out', blk));
    prev = sprintf('b%d_out', blk);
    inCh = hc;
end
lg = addLayers(lg, convolution1dLayer(1, 1, 'Name', 'head'));
lg = connectLayers(lg, prev, 'head');

net = dlnetwork(lg);

% ---- transfer weights from the imported (oracle) net ----
% TODO: map each built-in layer's Weights/Bias (and BN Scale/Offset/Mean/Variance) from the
% corresponding parameter in IMPORTEDNET. Inspect names with analyzeNetwork(importedNet).
% The Conv1d weight tensors from PyTorch may need permute/flip to match MATLAB's
% convolution1dLayer convention -- validate against the reference output after transfer.
net = local_transfer_weights(net, importedNet); %#ok<NASGU>

% ---- validate the rebuild against the oracle BEFORE returning (do not skip) ----
% x = single example; assert max|predict(net,x) - predict(importedNet,x)| < 1e-4
end

% ------------------------------------------------------------------------
function net = local_transfer_weights(net, importedNet) %#ok<INUSD>
% TEMPLATE STUB. Implement the family-specific parameter copy here. Keep it in one place so
% the whole family (every future checkpoint) reuses it. See references/rebuild-templates.md.
warning('rebuild_tcn_native:stub', ...
    ['Weight transfer is a per-family template stub -- implement the parameter mapping for ' ...
     'your imported net (analyzeNetwork to see names), then validate to <1e-4 vs the oracle.']);
end
