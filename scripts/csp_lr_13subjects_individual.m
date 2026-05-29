% csp_lr_13subjects_individual.m
% Per-subject CSP spatial patterns (CSP1 Left + CSP5 Right) for all 13 subjects.
% Late Mu: 3.2-3.8 s, 8-13 Hz, m=3.
% Uses EEGLAB topoplot() for all maps.
clear; clc;

%% Add EEGLAB to path
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
addpath(eeglab_dir);
eeglab nogui;

%% Paths
project_dir = '/Users/yuwan/code/eeg';
epoch_dir = fullfile(project_dir, 'derivatives', 'eeglab', '05_epoched');
out_dir = '/Users/yuwan/.openclaw/workspace/temp/csp_per_subject';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
n_subjects = numel(subjects);

% Config
t0 = 3.2; t1 = 3.8; lo = 8; hi = 13; m = 3;

% Load ref for chanlocs
fprintf('Loading EEGLAB structure for chanlocs...\n');
EEG_ref = pop_loadset('filename', 'sub001_epoched_8-30_auto90.set', ...
                      'filepath', epoch_dir);
chanlocs = EEG_ref.chanlocs;
n_ch = EEG_ref.nbchan;
ch_labels = {chanlocs.labels};
fprintf('Channels: %d\n', n_ch);

%% Process each subject
all_results = cell(n_subjects, 1);

for si = 1:n_subjects
    subj = subjects{si};
    fprintf('\n=== %s (%d/%d) ===\n', subj, si, n_subjects);
    
    % Load trials
    set_path = fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']);
    EEG = fast_load_epoched_set(set_path);
    fprintf('  Loaded %d trials\n', EEG.trials);
    
    % Separate Left / Right
    X_L = {}; X_R = {};
    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code), continue; end
        if code <= 6
            hand = 'L';
        else
            hand = 'R';
        end
        
        idx = EEG.times >= t0*1000 & EEG.times <= t1*1000;
        X = double(squeeze(EEG.data(:, idx, tr)));
        Xf = fft_bandpass_segment(X, EEG.srate, lo, hi);
        
        if strcmp(hand, 'L')
            X_L{end+1} = Xf;
        else
            X_R{end+1} = Xf;
        end
    end
    nL = numel(X_L); nR = numel(X_R);
    fprintf('  Left: %d trials, Right: %d trials\n', nL, nR);
    
    if nL < 4 || nR < 4
        fprintf('  *** SKIPPED: too few trials ***\n');
        all_results{si} = struct('subject', subj, 'skipped', true, ...
            'nL', nL, 'nR', nR);
        continue;
    end
    
    % Compute CSP
    C1 = 0; C2 = 0; n1 = 0; n2 = 0;
    for i = 1:nL
        X = X_L{i}; X = X - mean(X,2);
        trc = trace(X*X');
        if trc < 1e-30, continue; end
        C1 = C1 + (X*X') / trc; n1 = n1 + 1;
    end
    for i = 1:nR
        X = X_R{i}; X = X - mean(X,2);
        trc = trace(X*X');
        if trc < 1e-30, continue; end
        C2 = C2 + (X*X') / trc; n2 = n2 + 1;
    end
    C1 = C1 / max(n1,1); C2 = C2 / max(n2,1);
    R = C1 + C2 + eye(size(C1))*1e-10;
    
    [V, D] = eig(C1, R);
    [~, ord] = sort(diag(D), 'descend');
    V = V(:, ord);
    m_eff = min(m, floor(size(V,2)/2));
    W = [V(:, 1:m_eff) V(:, end-m_eff+1:end)]';
    n_pat = 2 * m_eff;
    
    % Sign-normalize
    c3_idx = find(strcmp(ch_labels, 'C3'));
    c4_idx = find(strcmp(ch_labels, 'C4'));
    for ki = 1:size(W,1)
        w = W(ki,:);
        if ~isempty(c3_idx) && ~isempty(c4_idx)
            if sign(w(c3_idx))*sign(w(c4_idx)) < 0 && abs(w(c3_idx)) > abs(w(c4_idx))
                w = -w;
            elseif sign(w(c3_idx))*sign(w(c4_idx)) < 0 && abs(w(c4_idx)) > abs(w(c3_idx))
                w = -w;
            elseif sign(w(c3_idx)) < 0 && abs(w(c3_idx)) > abs(w(c4_idx))
                w = -w;
            elseif sign(w(c4_idx)) < 0 && abs(w(c4_idx)) > abs(w(c3_idx))
                w = -w;
            end
        end
        if mean(w) < 0, w = -w; end
        W(ki,:) = w;
    end
    
    % Forward model pattern: A = C W^T (approximate)
    Rinv = pinv(R);
    pattern = (Rinv * C1 * W')' + (Rinv * C2 * W')';
    
    % Print top channels
    fprintf('  CSP1 (Left)  top: ');
    [~, si_csp1] = sort(abs(pattern(1,:)), 'descend');
    for kk = 1:min(5,n_ch), fprintf('%s ' , ch_labels{si_csp1(kk)}); end
    fprintf('\n');
    
    csp5_idx = min(5, n_pat);
    fprintf('  CSP%d (Right) top: ', csp5_idx);
    [~, si_csp5] = sort(abs(pattern(csp5_idx,:)), 'descend');
    for kk = 1:min(5,n_ch), fprintf('%s ' , ch_labels{si_csp5(kk)}); end
    fprintf('\n');
    
    all_results{si} = struct('subject', subj, 'skipped', false, ...
        'nL', nL, 'nR', nR, 'pattern', pattern, 'n_pat', n_pat);
end

%% Save results
save(fullfile(out_dir, 'csp_results.mat'), 'all_results', 'subjects', 'chanlocs', 'ch_labels');

%% ---- Figure 1: All 13 subjects, CSP1 only (13 x 1 grid) ----
fprintf('\nGenerating Figure 1: CSP1 (Left Hand) all subjects...\n');
figure('Position', [50, 50, 800, 2400], 'Color', 'white');

% Find global range for CSP1
all_csp1 = [];
for si = 1:n_subjects
    if ~all_results{si}.skipped
        all_csp1 = [all_csp1; all_results{si}.pattern(1, :)'];
    end
end
crange1 = max(abs(all_csp1)) * 1.1;

for si = 1:n_subjects
    subplot(n_subjects, 1, si);
    if all_results{si}.skipped
        text(0.5, 0.5, sprintf('%s: SKIPPED (L=%d, R=%d)', ...
            all_results{si}.subject, all_results{si}.nL, all_results{si}.nR), ...
            'Units', 'normalized', 'HorizontalAlignment', 'center', 'FontSize', 10);
        axis off; continue;
    end
    topoplot(all_results{si}.pattern(1, :)', chanlocs, ...
        'maplimits', [-crange1, crange1], ...
        'electrodes', 'on', ...
        'emarker', {'.', 'k', [], 1}, ...
        'plotchans', 1:n_ch);
    title(sprintf('%s  CSP1 (L=%d, R=%d)', ...
        all_results{si}.subject, all_results{si}.nL, all_results{si}.nR), ...
        'FontSize', 11);
end
sgtitle('CSP1 Spatial Patterns — Left Hand — All 13 Subjects', ...
    'FontSize', 14, 'FontWeight', 'bold');
colormap('jet');

out_csp1 = fullfile(out_dir, 'csp1_left_all_subjects.png');
exportgraphics(gcf, out_csp1, 'Resolution', 200);
fprintf('Saved: %s\n', out_csp1);
close(gcf);

%% ---- Figure 2: All 13 subjects, CSP5 only (13 x 1 grid) ----
fprintf('\nGenerating Figure 2: CSP5 (Right Hand) all subjects...\n');
figure('Position', [50, 50, 800, 2400], 'Color', 'white');

% Find global range for CSP5
all_csp5 = [];
for si = 1:n_subjects
    if ~all_results{si}.skipped
        csp5_i = min(5, all_results{si}.n_pat);
        all_csp5 = [all_csp5; all_results{si}.pattern(csp5_i, :)'];
    end
end
crange5 = max(abs(all_csp5)) * 1.1;

for si = 1:n_subjects
    subplot(n_subjects, 1, si);
    if all_results{si}.skipped
        text(0.5, 0.5, sprintf('%s: SKIPPED (L=%d, R=%d)', ...
            all_results{si}.subject, all_results{si}.nL, all_results{si}.nR), ...
            'Units', 'normalized', 'HorizontalAlignment', 'center', 'FontSize', 10);
        axis off; continue;
    end
    csp5_i = min(5, all_results{si}.n_pat);
    topoplot(all_results{si}.pattern(csp5_i, :)', chanlocs, ...
        'maplimits', [-crange5, crange5], ...
        'electrodes', 'on', ...
        'emarker', {'.', 'k', [], 1}, ...
        'plotchans', 1:n_ch);
    title(sprintf('%s  CSP%d (L=%d, R=%d)', ...
        all_results{si}.subject, csp5_i, all_results{si}.nL, all_results{si}.nR), ...
        'FontSize', 11);
end
sgtitle('CSP5 Spatial Patterns — Right Hand — All 13 Subjects', ...
    'FontSize', 14, 'FontWeight', 'bold');
colormap('jet');

out_csp5 = fullfile(out_dir, 'csp5_right_all_subjects.png');
exportgraphics(gcf, out_csp5, 'Resolution', 200);
fprintf('Saved: %s\n', out_csp5);
close(gcf);

%% ---- Individual figures: one per subject (CSP1 + CSP5 side by side) ----
fprintf('\nGenerating individual per-subject figures...\n');
for si = 1:n_subjects
    if all_results{si}.skipped, continue; end
    
    subj = all_results{si}.subject;
    pat = all_results{si}.pattern;
    n_pat = all_results{si}.n_pat;
    csp5_i = min(5, n_pat);
    nL = all_results{si}.nL;
    nR = all_results{si}.nR;
    
    vals = [pat(1,:)'; pat(csp5_i,:)'];
    crange = max(abs(vals)) * 1.1;
    
    figure('Position', [100, 100, 1000, 480], 'Color', 'white');
    
    subplot(1, 2, 1);
    topoplot(pat(1, :)', chanlocs, ...
        'maplimits', [-crange, crange], ...
        'electrodes', 'on', ...
        'emarker', {'.', 'k', [], 1}, ...
        'plotchans', 1:n_ch);
    title(sprintf('Left Hand  CSP1'), 'FontSize', 13, 'FontWeight', 'bold');
    
    subplot(1, 2, 2);
    topoplot(pat(csp5_i, :)', chanlocs, ...
        'maplimits', [-crange, crange], ...
        'electrodes', 'on', ...
        'emarker', {'.', 'k', [], 1}, ...
        'plotchans', 1:n_ch);
    title(sprintf('Right Hand  CSP%d', csp5_i), 'FontSize', 13, 'FontWeight', 'bold');
    
    sgtitle(sprintf('%s — CSP Spatial Patterns (L=%d, R=%d trials)', subj, nL, nR), ...
        'FontSize', 14, 'FontWeight', 'bold');
    colormap('jet');
    
    out_path = fullfile(out_dir, sprintf('%s_csp_lr.png', subj));
    exportgraphics(gcf, out_path, 'Resolution', 200);
    fprintf('  Saved: %s\n', out_path);
    close(gcf);
end

fprintf('\nDone. All outputs in: %s\n', out_dir);

%% ========== Helper Functions ==========

function EEG = fast_load_epoched_set(set_path)
    S = load(set_path, '-mat');
    if isfield(S, 'EEG'), EEG = S.EEG; else, EEG = S; end
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(fileparts(set_path), char(EEG.data));
        fid = fopen(fdt_path, 'rb', 'ieee-le');
        if fid < 0, error('Cannot open FDT: %s', fdt_path); end
        raw = fread(fid, [EEG.nbchan, EEG.pnts*EEG.trials], 'float32=>double');
        fclose(fid);
        EEG.data = reshape(raw, [EEG.nbchan, EEG.pnts, EEG.trials]);
    end
end

function code = epoch_task_code(EEG, tr)
    code = NaN;
    if isfield(EEG, 'epoch') && numel(EEG.epoch) >= tr && isfield(EEG.epoch(tr), 'eventtype')
        et = EEG.epoch(tr).eventtype;
        if iscell(et), vals = et; else, vals = {et}; end
        for i = 1:numel(vals)
            s = char(string(vals{i}));
            tok = regexp(s, 'T(\d\d)_task', 'tokens', 'once');
            if ~isempty(tok), code = str2double(tok{1}); return; end
        end
    end
end

function Xf = fft_bandpass_segment(X, fs, lo, hi)
    X = double(X); n = size(X,2);
    if n < 4, Xf = X; return; end
    X = X - mean(X,2);
    F = fft(X, [], 2);
    freqs = (0:n-1) * fs / n;
    mask = (freqs >= lo & freqs <= hi) | (freqs >= fs-hi & freqs <= fs-lo);
    F(:, ~mask) = 0;
    Xf = real(ifft(F, [], 2));
end
