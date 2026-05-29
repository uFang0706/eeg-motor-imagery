% csp_13_subjects_topomaps.m
% 13 subjects × 2 topomaps each = 26 topomaps (1 figure per subject)
% LOSO CSP: train on 12 subjects, get patterns, plot for this subject
clear; clc;

eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
addpath(eeglab_dir);
eeglab nogui;

epoch_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
out_dir   = '/Users/yuwan/.openclaw/workspace/temp/csp_per_subject';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
n_subj = numel(subjects);

% Load chanlocs from first subject
EEG_ref = pop_loadset('filename', 'sub001_epoched_8-30_auto90.set', 'filepath', epoch_dir);
chanlocs = EEG_ref.chanlocs;
ch_labels = {chanlocs.labels};
n_ch = EEG_ref.nbchan;
c3_idx = find(strcmp(ch_labels, 'C3'));
c4_idx = find(strcmp(ch_labels, 'C4'));

% Config: Late Mu, 3.2-3.8s, 8-13Hz, m=3
t0 = 3.2; t1 = 3.8; lo = 8; hi = 13; m = 3;
fprintf('Left vs Right, %.1f-%.1f s, %d-%d Hz, m=%d\n', t0, t1, lo, hi, m);

%% Load all subjects
all_subj_data = cell(n_subj, 1);  % each cell: {X, y}
for si = 1:n_subj
    subj = subjects{si};
    EEG = fast_load_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    Xs = {}; ys = {};
    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code), continue; end
        hand = 'L'; if code > 6, hand = 'R'; end
        idx = EEG.times >= t0*1000 & EEG.times <= t1*1000;
        X = double(EEG.data(:, idx, tr));
        Xf = fft_bandpass(X, EEG.srate, lo, hi);
        Xs{end+1} = Xf; ys{end+1} = hand;
    end
    all_subj_data{si} = {Xs, ys};
    nL = sum(strcmp(ys, 'L')); nR = sum(strcmp(ys, 'R'));
    fprintf('  %s: L=%d, R=%d\n', subj, nL, nR);
end

%% For each subject: train CSP on the other 12, compute spatial patterns
fprintf('\nComputing per-subject LOSO CSP patterns...\n');
for si = 1:n_subj
    test_subj = subjects{si};
    
    % Build training set: all subjects EXCEPT si
    train_X = {}; train_y = {};
    for sj = 1:n_subj
        if sj == si, continue; end
        d = all_subj_data{sj};
        train_X = [train_X, d{1}];
        train_y = [train_y, d{2}];
    end
    
    % CSP on training set
    C1 = zeros(n_ch); n1 = 0;
    C2 = zeros(n_ch); n2 = 0;
    for i = 1:numel(train_X)
        X = train_X{i} - mean(train_X{i}, 2);
        trc = trace(X*X');
        if trc < 1e-30, continue; end
        C = (X*X') / trc;
        if strcmp(train_y{i}, 'L'), C1 = C1 + C; n1 = n1 + 1;
        else, C2 = C2 + C; n2 = n2 + 1; end
    end
    C1 = C1 / n1; C2 = C2 / n2;
    R = C1 + C2 + eye(n_ch)*1e-10;
    
    [V, D] = eig(C1, R);
    [~, ord] = sort(real(diag(D)), 'descend');
    V = V(:, ord);
    m_eff = min(m, floor(size(V,2)/2));
    W = [V(:, 1:m_eff) V(:, end-m_eff+1:end)]';
    
    % Sign-normalize
    for ki = 1:size(W,1)
        w = W(ki,:);
        if sign(w(c3_idx))*sign(w(c4_idx)) < 0
            if abs(w(c3_idx)) > abs(w(c4_idx)), w = -w;
            else, w = -w; end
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
    pattern = (Rinv * C1 * W')' + (Rinv * C2 * W')';  % (2m, n_ch)
    
    % Key patterns: CSP1 = Left-prominent, CSP5 = Right-prominent
    pat_left  = pattern(1, :)';
    pat_right = pattern(5, :)';
    
    % Dynamic color range
    crange = max(max(abs(pat_left)), max(abs(pat_right))) * 1.1;
    if crange < 0.01, crange = 1; end
    if crange > 20, crange = 20; end  % cap extreme values
    
    % Print top channels
    [~, idxL] = sort(abs(pat_left), 'descend');
    [~, idxR] = sort(abs(pat_right), 'descend');
    fprintf('  %s: L-top=%s(%.1f) %s(%.1f) | R-top=%s(%.1f) %s(%.1f)\n', ...
        test_subj, ...
        ch_labels{idxL(1)}, pat_left(idxL(1)), ch_labels{idxL(2)}, pat_left(idxL(2)), ...
        ch_labels{idxR(1)}, pat_right(idxR(1)), ch_labels{idxR(2)}, pat_right(idxR(2)));
    
    % Figure
    fig = figure('Position', [50, 50, 1000, 480], 'Color', 'white', 'Visible', 'off');
    
    subplot(1, 2, 1);
    topoplot(pat_left, chanlocs, 'maplimits', [-crange, crange], ...
        'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
    title(sprintf('%s\nLeft Hand (CSP1)', test_subj), 'FontSize', 13, 'FontWeight', 'bold');
    
    subplot(1, 2, 2);
    topoplot(pat_right, chanlocs, 'maplimits', [-crange, crange], ...
        'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
    title(sprintf('%s\nRight Hand (CSP5)', test_subj), 'FontSize', 13, 'FontWeight', 'bold');
    
    sgtitle(sprintf('CSP Spatial Patterns — %s (LOSO, train on %d subjects)\nLate Mu (3.2–3.8 s, 8–13 Hz), m=%d', ...
        test_subj, n_subj-1, m_eff), 'FontSize', 12, 'FontWeight', 'bold');
    colormap('jet');
    h = colorbar('Position', [0.92, 0.15, 0.02, 0.7]);
    ylabel(h, 'Pattern Weight', 'FontSize', 10);
    
    out_path = fullfile(out_dir, sprintf('%s_csp_patterns.png', test_subj));
    exportgraphics(fig, out_path, 'Resolution', 150);
    close(fig);
end

fprintf('\nDone. Saved to %s\n', out_dir);

%% ========== Helpers ==========
function EEG = fast_load_set(set_path)
    S = load(set_path, '-mat');
    if isfield(S, 'EEG'), EEG = S.EEG; else, EEG = S; end
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(fileparts(set_path), char(EEG.data));
        fid = fopen(fdt_path, 'rb', 'ieee-le');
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

function Xf = fft_bandpass(X, fs, lo, hi)
    X = double(X); n = size(X,2);
    if n < 4, Xf = X; return; end
    X = X - mean(X,2);
    F = fft(X, [], 2);
    freqs = (0:n-1) * fs / n;
    mask = (freqs >= lo & freqs <= hi) | (freqs >= fs-hi & freqs <= fs-lo);
    F(:, ~mask) = 0;
    Xf = real(ifft(F, [], 2));
end
