function R = nn2simulink(ckptPath, varargin)
%NN2SIMULINK  PyTorch checkpoint -> validated dlnetwork + Simulink harness.
%
%   R = NN2SIMULINK(CKPTPATH) takes the path to a PyTorch .pt checkpoint (architecture is
%   read from its embedded params) and runs the full Stage-2 flow:
%     1) EXPORT   - calls the Python exporter (python/export.py) -> traced.pt + ONNX + ref
%     2) IMPORT   - auto-selects the route BY VALIDATION (see import_network_auto.m)
%     3) GENERATE - saves <name>_net.mat, writes nn_step_<name>.m, builds NN_<name>_harness.slx
%   Optionally validates against measured data, and returns a result struct R.
%
%   The generated harness uses an Interpreted MATLAB Function so predict() runs in the
%   interpreter -- for DESKTOP validation only. To test embeddability (library-free C),
%   run codegen_check.m on R.netFile afterwards.
%
%   Name-Value options:
%     'OutDir'     output folder                       (default <matlab>/../out)
%     'Name'       artifact base name                  (default: family from checkpoint)
%     'Scaler'     struct('target_mean',m,'target_scale',s) for output de-normalisation
%                  (default identity [0,1] -- SUPPLY YOUR DATASET'S SCALER for real units)
%     'ValData'    .mat with X_seq_raw + Y_seq_real for RMSE-vs-measured (default '' = skip)
%     'Tol'        import-fidelity tolerance           (default 1e-4)
%     'BuildModel' build the .slx harness              (default true)
%     'PyExe'      Python interpreter with torch/onnx/scipy
%                  (default: env PYTORCH2SIMULINK_PYEXE, else 'python')
%     'PyExport'   path to export.py                   (default <matlab>/../python/export.py)
%
%   Example:
%     R = nn2simulink('examples/checkpoints/tcn_synthetic.pt');
%     C = codegen_check(R.netFile);     % test library-free codegen
%
%   Requires: MATLAB R2025b Update 5+, Deep Learning Toolbox, and the free support packages
%   "Deep Learning Toolbox Converter for PyTorch Model Format" and "... for ONNX Model
%   Format". See docs/ and CITATION.cff.

here = fileparts(mfilename('fullpath'));

ip = inputParser;
ip.addParameter('OutDir', fullfile(here, '..', 'out'));
ip.addParameter('Name', '');
ip.addParameter('Scaler', struct('target_mean', 0, 'target_scale', 1));
ip.addParameter('ValData', '');
ip.addParameter('Tol', 1e-4);
ip.addParameter('BuildModel', true);
ip.addParameter('PyExe', local_default_pyexe());
ip.addParameter('PyExport', fullfile(here, '..', 'python', 'export.py'));
ip.parse(varargin{:});
o = ip.Results;
if ~exist(o.OutDir, 'dir'), mkdir(o.OutDir); end

% ================= Stage 1: EXPORT (Python) =================
nameArg = '';
if ~isempty(o.Name), nameArg = sprintf(' --name "%s"', o.Name); end
cmd = sprintf('"%s" "%s" --ckpt "%s" --out "%s"%s', o.PyExe, o.PyExport, ckptPath, o.OutDir, nameArg);
fprintf('[nn2simulink] exporting: %s\n', ckptPath);
[st, out] = system(cmd);
if st ~= 0 || isempty(regexp(out, 'EXPORT_OK', 'once'))
    error('nn2simulink:export', 'Export failed:\n%s', out);
end
name   = char(regexp(out, 'EXPORT_NAME=(\S+)',   'tokens', 'once'));
family = char(regexp(out, 'EXPORT_FAMILY=(\S+)', 'tokens', 'once'));
NF = str2double(char(regexp(out, 'EXPORT_NF=(\d+)', 'tokens', 'once')));
W  = str2double(char(regexp(out, 'EXPORT_W=(\d+)',  'tokens', 'once')));
traced = fullfile(o.OutDir, [name '_traced.pt']);
onnx   = fullfile(o.OutDir, [name '.onnx']);
ref    = load(fullfile(o.OutDir, [name '_ref.mat']));
fprintf('[nn2simulink] family=%s  NF=%d  W=%d\n', family, NF, W);

% ================= Stage 2: IMPORT (auto-route by validation) =================
[net, route, inputFmt, fidelity] = import_network_auto(traced, onnx, ref, NF, W, o.Tol);
fprintf('[nn2simulink] route=%s  inputFmt=%s  import-fidelity max|err|=%.3g\n', route, inputFmt, fidelity);

R = struct('name', name, 'family', family, 'route', route, 'inputFmt', inputFmt, ...
           'fidelity', fidelity, 'NF', NF, 'W', W, ...
           'netFile', '', 'stepFile', '', 'modelFile', '', 'rmse', NaN);

if strcmp(route, 'unsupported')
    warning('nn2simulink:unsupported', ...
        ['%s: neither importNetworkFromPyTorch nor importNetworkFromONNX reproduced the ' ...
         'reference within tol=%.1g. No model generated.'], name, o.Tol);
    return;
end

% ---- save the net + de-norm scalars ----
tmu = o.Scaler.target_mean; tsc = o.Scaler.target_scale; %#ok<NASGU>
netFile = fullfile(o.OutDir, [name '_net.mat']);
save(netFile, 'net', 'route', 'inputFmt', 'tmu', 'tsc', 'W', 'NF');
R.netFile = netFile;

% ================= Stage 3: GENERATE step fn + Simulink harness =================
if o.BuildModel
    R.stepFile  = local_write_step(o.OutDir, name);
    R.modelFile = local_build_harness(o.OutDir, name, ['nn_step_' name]);
    fprintf('[nn2simulink] generated %s + NN_%s_harness.slx\n', ['nn_step_' name '.m'], name);
end

% ================= optional: validate vs MEASURED =================
if ~isempty(o.ValData) && exist(o.ValData, 'file')
    R.rmse = local_validate_measured(net, inputFmt, o.ValData, W, NF, tmu, tsc);
    fprintf('[nn2simulink] vs MEASURED: RMSE=%.4f\n', R.rmse);
end
fprintf('[nn2simulink] DONE: %s (route=%s)\n', name, route);
end

% ------------------------------------------------------------------------
function pyexe = local_default_pyexe()
pyexe = getenv('PYTORCH2SIMULINK_PYEXE');
if isempty(pyexe), pyexe = 'python'; end
end

% ------------------------------------------------------------------------
function sf = local_write_step(outDir, name)
sf = fullfile(outDir, ['nn_step_' name '.m']);
L = {
  sprintf('function y = nn_step_%s(u)', name)
  '% Auto-generated by nn2simulink: window+predict step for an Interpreted MATLAB Function block.'
  'persistent net inFmt tmu tsc W NF buf'
  'if isempty(net)'
  '    here = fileparts(mfilename(''fullpath''));'
  sprintf('    S = load(fullfile(here, ''%s_net.mat''));', name)
  '    net=S.net; inFmt=S.inputFmt; tmu=S.tmu; tsc=S.tsc; W=S.W; NF=S.NF; buf=zeros(W,NF,''single'');'
  'end'
  'buf(1:end-1,:) = buf(2:end,:); buf(end,:) = single(u(:)).'';'
  'x = reshape(buf,[1 W NF]);'
  'if strcmp(inFmt,''CBT''), dl = dlarray(permute(x,[3 1 2]),''CBT''); else, dl = dlarray(x,''UUU''); end'
  'Y = predict(net,dl); yv = extractdata(Y);'
  'y = double(yv(end))*tsc + tmu;'
  'end'
};
fid = fopen(sf, 'w'); fprintf(fid, '%s\n', L{:}); fclose(fid);
end

% ------------------------------------------------------------------------
function mf = local_build_harness(outDir, name, stepFn)
mdl = ['NN_' name '_harness'];
if bdIsLoaded(mdl), close_system(mdl, 0); end
new_system(mdl);
add_block('simulink/Sources/From Workspace', [mdl '/Xin'], ...
    'VariableName', 'X_ts', 'SampleTime', '1e-3', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/User-Defined Functions/Interpreted MATLAB Function', [mdl '/NN'], ...
    'MATLABFcn', stepFn, 'OutputDimensions', '[1 1]', 'Output1D', 'off');
add_block('simulink/Sources/From Workspace', [mdl '/Yin'], ...
    'VariableName', 'Y_ts', 'SampleTime', '1e-3', 'Interpolate', 'off', ...
    'OutputAfterFinalValue', 'Holding final value');
add_block('simulink/Math Operations/Sum', [mdl '/Err'], 'Inputs', '+-');
add_block('simulink/Sinks/To Workspace', [mdl '/PredLog'], 'VariableName', 'pred_log', 'SaveFormat', 'Timeseries');
add_block('simulink/Sinks/To Workspace', [mdl '/ErrLog'],  'VariableName', 'err_log',  'SaveFormat', 'Timeseries');
add_line(mdl, 'Xin/1', 'NN/1', 'autorouting', 'on');
add_line(mdl, 'NN/1', 'Err/1', 'autorouting', 'on');
add_line(mdl, 'NN/1', 'PredLog/1', 'autorouting', 'on');
add_line(mdl, 'Yin/1', 'Err/2', 'autorouting', 'on');
add_line(mdl, 'Err/1', 'ErrLog/1', 'autorouting', 'on');
set_param(mdl, 'SolverType', 'Fixed-step', 'Solver', 'FixedStepDiscrete', 'FixedStep', '1e-3', 'StopTime', '2');
Simulink.BlockDiagram.arrangeSystem(mdl);
mf = fullfile(outDir, [mdl '.slx']);
save_system(mdl, mf); close_system(mdl, 0);
end

% ------------------------------------------------------------------------
function rmse = local_validate_measured(net, inputFmt, valData, W, NF, tmu, tsc)
S = load(valData);
X = single(S.X_seq_raw); Yr = double(S.Y_seq_real(:));
T = size(X, 1); N = T - W + 1;
Wins = zeros(N, W, NF, 'single');
for i = 1:N, Wins(i, :, :) = X(i:i+W-1, :); end
useCBT = strcmp(inputFmt, 'CBT');
try   % fast path: predict all windows in one batch
    if useCBT, dl = dlarray(permute(Wins, [3 1 2]), 'CBT'); else, dl = dlarray(Wins, 'UUU'); end
    A = double(squeeze(extractdata(predict(net, dl))));
    if size(A, 1) == N, yl = A(:, end); elseif size(A, 2) == N, yl = A(end, :).'; else, yl = A(:, end); end
    yp = yl * tsc + tmu; e = yp - Yr(W:end);
catch   % per-window fallback (e.g. a custom layer that cannot batch); strided subset
    idx = (1:10:N).'; yl = zeros(numel(idx), 1);
    for j = 1:numel(idx)
        w1 = reshape(Wins(idx(j), :, :), [1 W NF]);
        if useCBT, dl = dlarray(permute(w1, [3 1 2]), 'CBT'); else, dl = dlarray(w1, 'UUU'); end
        Yi = double(squeeze(extractdata(predict(net, dl)))); yl(j) = Yi(end);
    end
    yp = yl * tsc + tmu; e = yp - Yr(idx + W - 1);
end
rmse = sqrt(mean(e.^2));
end
