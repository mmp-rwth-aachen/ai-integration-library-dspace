function C = codegen_check(netFile, varargin)
%CODEGEN_CHECK  Test whether a network generates library-free embeddable C.
%
%   C = CODEGEN_CHECK(NETFILE) loads the dlnetwork saved by nn2simulink (a .mat with a
%   variable 'net', plus 'inputFmt','W','NF'), generates C with MATLAB Coder configured for
%   a GENERIC target -- coder.DeepLearningConfig('TargetLibrary','none') -- and then scans
%   the generated sources for includes of any third-party deep-learning library
%   (cuDNN / oneDNN / MKL-DNN / ARM Compute / BLAS). Zero such includes = the network is
%   deployable as plain, self-contained C with the weights compiled in.
%
%   This is the publication's deployability gate and stop line: "the model imports faithfully"
%   is proven by import_network_auto.m; "the model can actually be embedded" is proven HERE.
%   Networks carrying auto-generated ATEN/custom layers, or a GRU with HasStateInputs=true,
%   pass the import gate but FAIL this one -- which is exactly why the rebuild templates in
%   matlab/rebuild_templates/ (and docs/03_deployability.md) exist.
%
%   Name-Value options:
%     'InputFmt'  override the input format ('CT' | 'CBT' | 'UUU'); default: from NETFILE
%     'OutDir'    codegen working directory (default <netdir>/codegen_check)
%     'Cleanup'   remove the codegen dir afterwards (default false)
%
%   Returns struct C with fields:
%     ok               true if codegen succeeded AND externalIncludes is empty
%     codegenOk        codegen ran without error
%     externalIncludes cellstr of any offending #include lines found
%     nSourceFiles     number of generated C/C++/H files scanned
%     genDir           the codegen output directory
%     message          human-readable summary
%
%   Requires: MATLAB Coder + Embedded Coder, a C compiler (mex -setup C), and the free
%   support package "MATLAB Coder Interface for Deep Learning Libraries" (needed even for
%   TargetLibrary='none'). Verified recipe: R2025b Update 5, MinGW-w64.

s = load(netFile);
assert(isfield(s, 'net'), 'codegen_check:net', 'NETFILE must contain a variable ''net''.');
[netDir, netBase] = fileparts(netFile);

ip = inputParser;
ip.addParameter('InputFmt', '');
ip.addParameter('OutDir', fullfile(netDir, 'codegen_check'));
ip.addParameter('Cleanup', false);
ip.parse(varargin{:});
o = ip.Results;

W  = local_get(s, 'W', 20);
NF = local_get(s, 'NF', 5);
inputFmt = o.InputFmt;
if isempty(inputFmt)
    inFmtNet = local_get(s, 'inputFmt', 'CBT');
    % For codegen of a single real-time step we use a single-sequence format:
    %   recurrent / sequence nets  -> 'CBT'  (channels-batch-time, batch = 1)
    %   otherwise                  -> 'CT'   (channels-time, one sequence)
    if strcmpi(inFmtNet, 'CBT'), inputFmt = 'CBT'; else, inputFmt = 'CT'; end
end

C = struct('ok', false, 'codegenOk', false, 'externalIncludes', {{}}, ...
           'nSourceFiles', 0, 'genDir', o.OutDir, 'message', '');

% ---- write a codegen entry function that loads the net and runs one predict ----
if ~exist(o.OutDir, 'dir'), mkdir(o.OutDir); end
entryName = ['cg_step_' netBase];
entryFile = fullfile(o.OutDir, [entryName '.m']);
switch upper(inputFmt)
    case 'CT',  exampleExpr = sprintf('coder.typeof(single(0), [%d %d])',   NF, W);   fmt = 'CT';
    case 'CBT', exampleExpr = sprintf('coder.typeof(single(0), [%d 1 %d])', NF, W);   fmt = 'CBT';
    case 'UUU', exampleExpr = sprintf('coder.typeof(single(0), [1 %d %d])', W, NF);   fmt = 'UUU';
    otherwise,  error('codegen_check:fmt', 'Unknown InputFmt %s', inputFmt);
end
copyfile(netFile, fullfile(o.OutDir, [netBase '.mat']));
L = {
  sprintf('function y = %s(x) %%#codegen', entryName)
  sprintf('%% Auto-generated deployability probe for %s (library-free C).', netBase)
  'persistent net'
  'if isempty(net)'
  sprintf('    net = coder.loadDeepLearningNetwork(''%s.mat'');', netBase)
  'end'
  sprintf('dlx = dlarray(single(x), ''%s'');', fmt)
  'dly = predict(net, dlx);'
  'y   = extractdata(dly);'
  'end'
};
fid = fopen(entryFile, 'w'); fprintf(fid, '%s\n', L{:}); fclose(fid);

% ---- configure MATLAB Coder for a generic (library-free) target ----
cfg = coder.config('lib');
cfg.TargetLang = 'C';
cfg.DeepLearningConfig = coder.DeepLearningConfig('TargetLibrary', 'none');

oldDir = pwd; cd(o.OutDir);
cleaner = onCleanup(@() cd(oldDir));
try
    codegen('-config', cfg, entryName, '-args', {eval(exampleExpr)}, '-d', 'gen');
    C.codegenOk = true;
catch ME
    C.message = sprintf('codegen FAILED: %s', ME.message);
    return;   % failure here is itself an informative result (see help)
end

% ---- scan generated sources for third-party DL-library includes ----
genDir = fullfile(o.OutDir, 'gen');
files = [dir(fullfile(genDir, '**', '*.c')); dir(fullfile(genDir, '**', '*.cpp')); dir(fullfile(genDir, '**', '*.h'))];
C.nSourceFiles = numel(files);
badPat = {'cudnn', 'cublas', 'mkldnn', 'onednn', 'dnnl', 'mkl_', 'arm_compute', 'cblas', 'openblas'};
hits = {};
for k = 1:numel(files)
    txt = string(fileread(fullfile(files(k).folder, files(k).name)));
    lines = splitlines(txt);
    inc = lines(startsWith(strip(lines), '#include'));
    for j = 1:numel(inc)
        low = lower(inc(j));
        if any(cellfun(@(p) contains(low, p), badPat))
            hits{end+1} = sprintf('%s: %s', files(k).name, strip(inc(j))); %#ok<AGROW>
        end
    end
end
C.externalIncludes = hits;
C.ok = C.codegenOk && isempty(hits);
if C.ok
    C.message = sprintf('OK: library-free C generated (%d source files, 0 external DL-lib includes).', C.nSourceFiles);
else
    C.message = sprintf('codegen ran but found %d external DL-lib include(s).', numel(hits));
end

if o.Cleanup, try, rmdir(o.OutDir, 's'); catch, end; end
end

% ------------------------------------------------------------------------
function v = local_get(s, f, dflt)
if isfield(s, f), v = s.(f); else, v = dflt; end
end
