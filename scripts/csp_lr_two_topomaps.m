% csp_lr_two_topomaps.m
% Generate exactly 2 CSP scalp topomaps: Left Hand (CSP1) and Right Hand (CSPn)
% Late Mu window: 3.2-3.8 s, 8-13 Hz, m=3, 13-fold subject LOSO
clear; clc;

project_dir = '/Users/yuwan/code/eeg';
epoch_dir = fullfile(project_dir, 'derivatives', 'eeglab', '05_epoched');
out_dir = '/Users/yuwan/.openclaw/workspace/temp';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

% Channel layout (from channel_labels.csv)
ch_labels = {'Fp1','Fz','F3','F7','FT9','FC5','FC1','C3','T7','TP9','CP5','CP1',...
             'Pz','P3','P7','O1','Oz','O2','P4','P8','TP10','CP6','CP2','Cz',...
             'C4','T8','FT10','FC6','FC2','F4','F8','Fp2'};
ch_theta = [-17.926, 0, -39.947, -53.913, -71.607, -69.332, -44.925, ...
            -90, -90, -108.393, -110.668, -135.075, 180, -140.053, ...
            -126.087, -162.074, 180, 162.074, 140.103, 126.133, 108.393, ...
            110.668, 135.075, 0, 90, 90, 71.607, 69.332, 44.925, 39.897, ...
            53.867, 17.926];
ch_radius = [0.5149, 0.2534, 0.3446, 0.5281, 0.6649, 0.4082, 0.1812, ...
             0.2667, 0.5332, 0.6649, 0.4082, 0.1812, 0.2534, 0.3446, ...
             0.5281, 0.5149, 0.5067, 0.5149, 0.3445, 0.5281, 0.6649, ...
             0.4082, 0.1812, 0, 0.2667, 0.5332, 0.6649, 0.4082, 0.1812, ...
             0.3445, 0.5281, 0.5149];
n_ch = numel(ch_labels);

% Config: Left vs Right, late mu
t0 = 3.2; t1 = 3.8; lo = 8; hi = 13; m = 3;
fprintf('Left vs Right, %.1f-%.1f s, %d-%d Hz, m=%d\n', t0, t1, lo, hi, m);

%% Load all trials
fprintf('Loading trials...\n');
Trials = struct('subject',{},'code',{},'hand',{},'data',{},'times',{},'srate',{});
for s = 1:numel(subjects)
    subj = subjects{s};
    EEG = fast_load_epoched_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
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

%% Prepare Left vs Right data for the target window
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
fprintf('Prepared %d trials: %s=%d, %s=%d\n', numel(Xs), labels{1}, sum(strcmp(ys,labels{1})), labels{2}, sum(strcmp(ys,labels{2})));

%% Subject-LOSO CSP: accumulate patterns
n_pat = 2 * m;
pat_sum = zeros(n_ch, n_pat);
n_folds = 0;

for si = 1:numel(subjects)
    test_subj = subjects{si};
    train_idx = find(~strcmp(ss, test_subj));
    test_idx = find(strcmp(ss, test_subj));
    if isempty(train_idx) || isempty(test_idx), continue; end
    
    Xtr = Xs(train_idx); ytr = ys(train_idx);
    
    % Compute CSP on training set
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
    
    % Sign-normalize (make C4 and C3 interpretable)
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
    
    % Forward model: A = R^{-1} (C1 + C2) W'
    Rinv = pinv(R);
    pattern = zeros(n_pat, n_ch);
    pattern = pattern + (Rinv * C1 * W')';
    pattern = pattern + (Rinv * C2 * W')';
    
    pat_sum = pat_sum + pattern';
    n_folds = n_folds + 1;
    fprintf('  Fold %d/%d (%s): n_train=%d\n', n_folds, numel(subjects), test_subj, numel(Xtr));
end

mean_pattern = pat_sum / n_folds;  % (n_ch, n_pat)
fprintf('\n%d valid LOSO folds.\n', n_folds);

%% Print key channels
fprintf('\n=== CSP1 (Left-prominent, most Left hand variance) ===\n');
[~, sort_idx] = sort(abs(mean_pattern(:,1)), 'descend');
for kj = 1:min(8, n_ch)
    chn = ch_labels{sort_idx(kj)};
    val = mean_pattern(sort_idx(kj), 1);
    fprintf('  %s: %+.4f\n', chn, val);
end

fprintf('\n=== CSP%d (Right-prominent, most Right hand variance) ===\n', n_pat);
[~, sort_idx] = sort(abs(mean_pattern(:,n_pat)), 'descend');
for kj = 1:min(8, n_ch)
    chn = ch_labels{sort_idx(kj)};
    val = mean_pattern(sort_idx(kj), n_pat);
    fprintf('  %s: %+.4f\n', chn, val);
end

fprintf('\n=== CSP5 (Right-prominent) ===\n');
[~, sort_idx] = sort(abs(mean_pattern(:,5)), 'descend');
for kj = 1:min(8, n_ch)
    chn = ch_labels{sort_idx(kj)};
    val = mean_pattern(sort_idx(kj), 5);
    fprintf('  %s: %+.4f\n', chn, val);
end

%% Generate figure: 2 topomaps side by side
fprintf('\nGenerating figure...\n');

% Dynamic color range
all_vals = [mean_pattern(:,1); mean_pattern(:,5)];
crange = max(abs(all_vals)) * 1.1;
if crange < 0.01, crange = 1; end

fig = figure('Position', [100, 100, 1000, 480], 'Color', 'white');

% Left panel: CSP1 (Left Hand)
subplot(1, 2, 1);
topoplot_multi(mean_pattern(:,1), ch_theta, ch_radius, n_ch, crange);
title(sprintf('Left Hand  (%s)\nCSP1  %s-prominent', labels{1}, labels{1}), 'FontSize', 13, 'FontWeight', 'bold');

% Right panel: CSP5 (Right Hand)  
subplot(1, 2, 2);
topoplot_multi(mean_pattern(:,5), ch_theta, ch_radius, n_ch, crange);
title(sprintf('Right Hand  (%s)\nCSP5  %s-prominent', labels{2}, labels{2}), 'FontSize', 13, 'FontWeight', 'bold');

sgtitle(sprintf('CSP Spatial Patterns — Left vs Right Hand\nLate Mu (3.2–3.8 s, 8–13 Hz), m=%d, %d-fold subject LOSO', m, n_folds), ...
    'FontSize', 14, 'FontWeight', 'bold');

% Shared colorbar
h = colorbar('Position', [0.92, 0.15, 0.02, 0.7]);
ylabel(h, 'Spatial Pattern Weight (a.u.)', 'FontSize', 10);

out_path = fullfile(out_dir, 'csp_left_right_topomaps.png');
saveas(fig, out_path);
fprintf('Saved: %s\n', out_path);
close(fig);

%% ========== Helper Functions ==========

function topoplot_multi(vals, theta, radius, n_ch, crange)
    vals = vals(:)';
    theta = theta(:)'; radius = radius(:)';
    valid = ~isnan(vals) & ~isnan(theta) & ~isnan(radius);
    if sum(valid) < 4, return; end
    
    x = radius .* cosd(theta);
    y = radius .* sind(theta);
    xv = x(valid); yv = y(valid); vv = vals(valid);
    
    xi = linspace(-1.1, 1.1, 100);
    yi = linspace(-1.1, 1.1, 100);
    [XI, YI] = meshgrid(xi, yi);
    
    F = scatteredInterpolant(xv', yv', vv', 'natural');
    ZI = F(XI, YI);
    mask = sqrt(XI.^2 + YI.^2) > 1.05;
    ZI(mask) = NaN;
    
    imagesc(xi, yi, ZI, [-crange, crange]);
    colormap(jet);
    axis equal off;
    
    hold on;
    theta_head = linspace(-pi, pi, 100);
    plot(cos(theta_head), sin(theta_head), 'k-', 'LineWidth', 1.5);
    plot([0 0 -0.08], [0.95 1.05 0.95], 'k-', 'LineWidth', 1.5);
    
    % Electrode dots colored by value
    for i = 1:n_ch
        if valid(i)
            scatter(x(i), y(i), 40, vals(i), 'filled', ...
                'MarkerEdgeColor', 'k', 'LineWidth', 0.5);
        end
    end
    hold off;
    caxis([-crange, crange]);
end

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
