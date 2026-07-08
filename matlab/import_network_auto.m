function [net, route, inputFmt, fidelity] = import_network_auto(traced, onnx, ref, NF, W, tol)
%IMPORT_NETWORK_AUTO  Import a network and choose the route BY VALIDATION, not by rule.
%
%   [net, route, inputFmt, fidelity] = IMPORT_NETWORK_AUTO(TRACED, ONNX, REF, NF, W, TOL)
%
%   This is the core of the methodology. Given both a TorchScript trace and an ONNX graph of
%   the same model, plus a reference input/output pair produced by the source framework
%   (REF, loaded from <name>_ref.mat -- see python/export.py), it:
%
%     1. tries importNetworkFromPyTorch, runs predict on the reference input, and accepts the
%        result ONLY if max|y - y_ref| < TOL  ->  route = "pytorch";
%     2. otherwise tries importNetworkFromONNX (stripping the VerifyBatchSizeLayer that a
%        fixed-batch export leaves behind), validates the same way  ->  route = "onnx";
%     3. otherwise returns route = "unsupported" and net = [].
%
%   The reference output is the ARBITER. This makes route selection robust to MATLAB version
%   changes: a release that starts importing a construct on the PyTorch branch simply makes
%   that branch start passing -- no code change here. (E.g. native nn.GRU import maturing
%   across releases, or the R2026a torch.export path -- see docs/02_import_routing.md.)
%
%   INPUTS
%     traced   path to <name>_traced.pt
%     onnx     path to <name>.onnx
%     ref      struct with fields x_example [W x NF], y_example_seq [W x 1] (from load())
%     NF, W    num_features, window length
%     tol      import-fidelity tolerance (e.g. 1e-4)
%
%   OUTPUTS
%     net       the imported dlnetwork (or [])
%     route     'pytorch' | 'onnx' | 'unsupported'
%     inputFmt  the dlarray format the net expects at inference: 'UUU' | 'CBT'
%     fidelity  max|y - y_ref| of the accepted route (Inf if unsupported)
%
%   NOTE: "imports faithfully" is NOT the same as "generates embeddable code". A net can pass
%   this gate to ~1e-6 and still fail code generation (auto-generated ATEN/custom layers,
%   HasStateInputs=true, etc.). Use codegen_check.m to test deployability separately.

xe   = single(ref.x_example);
yref = double(ref.y_example_seq(:));
net = []; route = 'unsupported'; inputFmt = ''; fidelity = inf;

% ---- Route A: importNetworkFromPyTorch (U-labelled, PyTorch dim order [B T C]) ----
try
    n  = importNetworkFromPyTorch(traced);
    dl = dlarray(reshape(xe, [1 W NF]), 'UUU');
    n  = initialize(n, dl);
    y  = double(squeeze(extractdata(predict(n, dl)))); y = y(:);
    f  = max(abs(y - yref));
    if f < tol
        net = n; route = 'pytorch'; inputFmt = 'UUU'; fidelity = f; return;
    end
catch
    % fall through to ONNX
end

% ---- Route B: importNetworkFromONNX ----
try
    n = importNetworkFromONNX(onnx);

    % A fixed-batch (=1) ONNX export leaves a VerifyBatchSizeLayer: remove and reconnect.
    vb = find(arrayfun(@(L) isa(L, 'nnet.onnx.layer.VerifyBatchSizeLayer'), n.Layers));
    if ~isempty(vb)
        vbn = n.Layers(vb).Name;
        s = string(n.Connections.Source);
        d = string(n.Connections.Destination);
        n = removeLayers(n, vbn);
        n = connectLayers(n, char(s(d == vbn)), char(d(s == vbn)));
    end

    % A SequenceInputLayer wants channels-batch-time ('CBT'); a generic input layer -> 'UUU'.
    L = n.Layers(1);
    isSeq  = isa(L, 'nnet.cnn.layer.SequenceInputLayer');
    hasT   = isprop(L, 'InputFormat') && contains(char(string(L.InputFormat)), 'T');
    useCBT = isSeq || hasT;

    if useCBT
        dl = dlarray(permute(reshape(xe, [1 W NF]), [3 1 2]), 'CBT');
    else
        dl = dlarray(reshape(xe, [1 W NF]), 'UUU');
    end
    if ~n.Initialized
        try
            n = initialize(n);        % SequenceInputLayer initialises with no example
        catch
            n = initialize(n, dl);    % generic input layer needs the example
        end
    end
    y = double(squeeze(extractdata(predict(n, dl)))); y = y(:);
    f = max(abs(y - yref));
    if f < tol
        net = n; route = 'onnx';
        if useCBT, inputFmt = 'CBT'; else, inputFmt = 'UUU'; end
        fidelity = f; return;
    end
catch
    % fall through to unsupported
end
end
