% csp_lr_two_topomaps_eeglab.m
% CSP spatial patterns using EEGLAB topoplot() for professional scalp maps.
% Late Mu: 3.2-3.8 s, 8-13 Hz, m=3, 13-fold subject LOSO.
clear; clc;

%% Add EEGLAB to path
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
addpath(eeglab_dir);
% Start EEGLAB (needed for topoplot internal functions)
eeglab nogui;

%% Paths
project_dir = '/Users/yuwan/code/eeg';
epoch_dir = fullfile(project_dir, 'derivatives', 'eeglab', '05_epoched');
out_dir = '/Users/yuwan/.openclaw/workspace/temp';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

%% Load first subject to get EEGLAB EEG structure (for chanlocs + topoplot)
fprintf('Loading EEGLAB structure from sub001...\n');
EEG_ref = pop_loadset('filename', 'sub001_epoched_8-30_auto90.set', ...
                      'filepath', epoch_dir);
chanlocs = EEG_ref.chanlocs;
n_ch = EEG_ref.nbchan;

% Channel labels
ch_labels = {chanlocs.labels};
fprintf('Channels: %d\n', n_ch);

% Config
t0 = 3.2; t1 = 3.8; lo = 8; hi = 13; m = 3;
fprintf('Left vs Right, %.1f-%.1f s, %d-%d Hz, m=%d\n', t0, t1, lo, hi, m);

%% Load all trials
fprintf('Loading trials...\n');
Trials = struct('subject',{},'code',{},'hand',{},'data',{},'times',{},'srate',{});
for s = 1:numel(subjects)
    subj = subjects{s};
    set_path = fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']);
    EEG = fast_load_epoched_set(set_path);
    fprintf('  %s: %d trials\n', subj, EEG.trials);
    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code), continue; end
        hand = 'L'; if code > 6, hand = 'R'; end
        rec.subject = subj; rec.code = code; rec.hand = hand;
        rec.data = double(squeeze(EEG.data(:,:,tr)));
        rec.times = double(EEG.times); rec.srate = EEG.srate;
        Trials(end+1) = rec;
    end
end
fprintf('Loaded %d trials total.\n', numel(Trials));

%% Prepare Left vs Right trials
Xs = {}; ys = {}; ss = {};
for i = 1:numel(Trials)
    subj = Trials(i).subject;
    if ~any(strcmp(subjects, subj)), continue; end
    hand = Trials(i).hand;
    if ~(strcmp(hand,'L') || strcmp(hand,'R')), continue; end
    idx = Trials(i).times >= t0*1000 & Trials(i).times <= t1*1000;
    X = Trials(i).data(:, idx);
    Xf = fft_bandpass_segment(X, Trials(i).srate, lo, hi);
    Xs{end+1} = Xf; ys{end+1} = hand; ss{end+1} = subj;
end
labels = unique(ys);
fprintf('Prepared %d trials: %s=%d, %s=%d\n', numel(Xs), ...
    labels{1}, sum(strcmp(ys,labels{1})), labels{2}, sum(strcmp(ys,labels{2})));

%% Subject-LOSO CSP
n_pat = 2 * m;
pat_sum = zeros(n_ch, n_pat);
n_folds = 0;

for si = 1:numel(subjects)
    test_subj = subjects{si};
    train_idx = find(~strcmp(ss, test_subj));
    test_idx = find(strcmp(ss, test_subj));
    if isempty(train_idx) || isempty(test_idx), continue; end
    
    Xtr = Xs(train_idx); ytr = ys(train_idx);
    
    % Compute CSP
    C1 = 0; C2 = 0; n1 = 0; n2 = 0;
    for i = 1:numel(Xtr)
        X = Xtr{i}; X = X - mean(X,2);
        trc = trace(X*X');
        if trc < 1e-30, continue; end
        C = (X*X') / trc;
        if strcmp(ytr{i}, labels{1})
            C1 = C1 + C; n1 = n1 + 1;
        else
            C2 = C2 + C; n2 = n2 + 1;
        end
    end
    C1 = C1 / max(n1,1); C2 = C2 / max(n2,1);
    R = C1 + C2 + eye(size(C1))*1e-10;
    
    [V, D] = eig(C1, R);
    [~, ord] = sort(diag(D), 'descend');
    V = V(:, ord);
    m_eff = min(m, floor(size(V,2)/2));
    W = [V(:, 1:m_eff) V(:, end-m_eff+1:end)]';
    
    % Sign-normalize
    c3_idx = find(strcmp(ch_labels, 'C3'));
    c4_idx = find(strcmp(ch_labels, 'C4'));
    for ki = 1:size(W,1)
        w = W(ki,:);
        if sign(w(c3_idx))*sign(w(c4_idx)) < 0 && abs(w(c3_idx)) > abs(w(c4_idx))
            w = -w;
        elseif sign(w(c3_idx))*sign(w(c4_idx)) < 0 && abs(w(c4_idx)) > abs(w(c3_idx))
            w = -w;
        elseif sign(w(c3_idx)) < 0 && abs(w(c3_idx)) > abs(w(c4_idx))
            w = -w;
        elseif sign(w(c4_idx)) < 0 && abs(w(c4_idx)) > abs(w(c3_idx))
            w = -w;
        end
        if mean(w) < 0, w = -w; end
        W(ki,:) = w;
    end
    
    % Forward model pattern
    Rinv = pinv(R);
    pattern = zeros(n_pat, n_ch);
    pattern = pattern + (Rinv * C1 * W')';
    pattern = pattern + (Rinv * C2 * W')';
    
    pat_sum = pat_sum + pattern';
    n_folds = n_folds + 1;
    fprintf('  Fold %d/%d (%s): n_train=%d\n', n_folds, numel(subjects), test_subj, numel(Xtr));
end

mean_pattern = pat_sum / n_folds;
fprintf('\n%d valid LOSO folds.\n', n_folds);

%% Print key channels
fprintf('\n=== CSP1 (Left-prominent) ===\n');
[~, sort_idx] = sort(abs(mean_pattern(:,1)), 'descend');
for kj = 1:min(8, n_ch)
    fprintf('  %s: %+.4f\n', ch_labels{sort_idx(kj)}, mean_pattern(sort_idx(kj), 1));
end

fprintf('\n=== CSP5 (Right-prominent) ===\n');
[~, sort_idx] = sort(abs(mean_pattern(:,5)), 'descend');
for kj = 1:min(8, n_ch)
    fprintf('  %s: %+.4f\n', ch_labels{sort_idx(kj)}, mean_pattern(sort_idx(kj), 5));
end

%% Draw using EEGLAB topoplot
fprintf('\nGenerating figure with EEGLAB topoplot()...\n');

% Dynamic color range
all_vals = [mean_pattern(:,1); mean_pattern(:,5)];
crange = max(abs(all_vals)) * 1.1;

figure('Position', [100, 100, 1000, 480], 'Color', 'white');

% Left: CSP1
subplot(1, 2, 1);
topoplot(mean_pattern(:,1), chanlocs, ...
    'maplimits', [-crange, crange], ...
    'electrodes', 'on', ...
    'emarker', {'.', 'k', [], 1}, ...
    'plotchans', 1:n_ch);
title(sprintf('Left Hand  (%s)\nCSP1', labels{1}), ...
    'FontSize', 14, 'FontWeight', 'bold');

% Right: CSP5
subplot(1, 2, 2);
topoplot(mean_pattern(:,5), chanlocs, ...
    'maplimits', [-crange, crange], ...
    'electrodes', 'on', ...
    'emarker', {'.', 'k', [], 1}, ...
    'plotchans', 1:n_ch);
title(sprintf('Right Hand  (%s)\nCSP5', labels{2}), ...
    'FontSize', 14, 'FontWeight', 'bold');

sgtitle({'CSP Spatial Patterns — Left vs Right Hand', ...
         sprintf('Late Mu (3.2–3.8 s, 8–13 Hz), m=%d, %d-fold subject LOSO', m, n_folds)}, ...
    'FontSize', 14, 'FontWeight', 'bold');

colormap('jet');
% Colorbar
cbar_axes = colorbar('Position', [0.92 0.15 0.02 0.7]);
ylabel(cbar_axes, 'Spatial Pattern Weight (a.u.)', 'FontSize', 11);

out_path = fullfile(out_dir, 'csp_left_right_topomaps.png');
exportgraphics(gcf, out_path, 'Resolution', 200);
fprintf('Saved: %s\n', out_path);
close(gcf);

fprintf('\nDone.\n');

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
