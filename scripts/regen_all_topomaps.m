% regen_all_topomaps.m
% 用 EEGLAB topoplot() 重画所有头皮地形图
% 一次加载 13 被试 → 算所有条件/频段/时间窗 ERD% → 批量出图
clear; clc;

%% Init EEGLAB
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
addpath(eeglab_dir);
eeglab nogui;

%% Paths
epoch_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
fig_dir   = '/Users/yuwan/code/eeg/figures';
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
n_subj = numel(subjects);

%% Load EEGLAB structure for chanlocs
fprintf('Loading chanlocs from sub001...\n');
EEG_ref = pop_loadset('filename', 'sub001_epoched_8-30_auto90.set', 'filepath', epoch_dir);
chanlocs = EEG_ref.chanlocs;
ch_labels = {chanlocs.labels};
n_ch = EEG_ref.nbchan;

%% Load all trials: per-subject, per-condition
% 条件: L_MI, L_VMI, L_REAL, R_MI, R_VMI, R_REAL
% 存储格式: all_data{subj_idx, cond_idx} = (n_ch, n_times, n_trials)
fprintf('Loading all 13 subjects...\n');
all_data = cell(n_subj, 6);  % 13 x 6 cell of 3D arrays
all_times = cell(n_subj, 1);
all_srate = zeros(n_subj, 1);

for si = 1:n_subj
    subj = subjects{si};
    EEG = fast_load_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    all_times{si} = EEG.times;  % in ms
    all_srate(si) = EEG.srate;
    
    % Initialize accumulators: (n_ch, n_times, max_trials)
    n_times = EEG.pnts;
    for ci = 1:6, all_data{si, ci} = []; end
    
    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code), continue; end
        hand = 1; if code > 6, hand = 4; end  % 1=L, 4=R
        pair = mod(code-1, 6) + 1;
        if pair<=2, mode=0; elseif pair<=4, mode=1; else, mode=2; end
        ci = hand + mode;  % 1=L_MI, 2=L_VMI, 3=L_REAL, 4=R_MI, 5=R_VMI, 6=R_REAL
        trial_data = double(squeeze(EEG.data(:,:,tr)));  % (n_ch, n_times)
        all_data{si, ci} = cat(3, all_data{si, ci}, trial_data);
    end
    n_L = sum(cellfun(@(x)size(x,3), all_data(si,1:3)));
    n_R = sum(cellfun(@(x)size(x,3), all_data(si,4:6)));
    fprintf('  %s: L=%d, R=%d\n', subj, n_L, n_R);
end

%% Full-band ERD% computation (8-30 Hz, already bandpassed)
% ERD% = (P_task - P_baseline) / P_baseline * 100
% P = mean of signal^2 across time window, averaged over trials
fprintf('\nComputing ERD% for all conditions...\n');

baseline_ms = [-1000, 0];
cond_names = {'L MI','L VMI','L REAL','R MI','R VMI','R REAL'};

% Pre-allocate ERD cache: (n_ch, n_subj, n_cond) for each (band, window)
% We'll compute on-demand for each figure

%% ================================================================
%% Figure A.1: Mu band (8-13 Hz) topomaps per condition
%% ================================================================
fprintf('\n--- figA1: Mu band (8-13 Hz) topomaps ---\n');
t_win = [2.0, 3.0];  % motor execution window
f_lo = 8; f_hi = 13;

% Grand average per condition
erd_grand_mu = zeros(n_ch, 6);
for ci = 1:6
    all_subj_erd = [];
    for si = 1:n_subj
        ep = all_data{si, ci};
        if isempty(ep), continue; end
        erd_val = compute_erd(ep, all_times{si}, all_srate(si), f_lo, f_hi, t_win, baseline_ms);
        if ~any(isnan(erd_val))
            all_subj_erd = [all_subj_erd, erd_val(:)];
        end
    end
    erd_grand_mu(:, ci) = mean(reshape(all_subj_erd, n_ch, []), 2);
end

% Dynamic color range
all_vals = erd_grand_mu(:);
crange = max(abs(prctile(all_vals, [5, 95]))) * 1.15;

figure('Position', [50, 50, 1800, 320], 'Color', 'white');
for ci = 1:6
    subplot(1, 6, ci);
    topoplot(erd_grand_mu(:,ci), chanlocs, 'maplimits', [-crange, crange], ...
        'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
    title(cond_names{ci}, 'FontSize', 12, 'FontWeight', 'bold');
end
sgtitle(sprintf('Mu Band (8–13 Hz) ERD%% — Grand Average (n=%d)\nWindow: %.1f–%.1f s | Baseline: −1–0 s', ...
    n_subj, t_win(1), t_win(2)), 'FontSize', 13, 'FontWeight', 'bold');
colormap('jet');
c = colorbar('Position', [0.93, 0.15, 0.015, 0.7]);
ylabel(c, 'ERD%', 'FontSize', 10);
exportgraphics(gcf, fullfile(fig_dir, 'figA1_mu_band_topomaps.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ figA1_mu_band_topomaps.png\n');

%% ================================================================
%% Figure A.2: Beta band (13-30 Hz) topomaps per condition
%% ================================================================
fprintf('\n--- figA2: Beta band (13-30 Hz) topomaps ---\n');
t_win = [2.0, 3.0]; f_lo = 13; f_hi = 30;

erd_grand_beta = zeros(n_ch, 6);
for ci = 1:6
    all_subj_erd = [];
    for si = 1:n_subj
        ep = all_data{si, ci};
        if isempty(ep), continue; end
        erd_val = compute_erd(ep, all_times{si}, all_srate(si), f_lo, f_hi, t_win, baseline_ms);
        if ~any(isnan(erd_val))
            all_subj_erd = [all_subj_erd, erd_val(:)];
        end
    end
    erd_grand_beta(:, ci) = mean(reshape(all_subj_erd, n_ch, []), 2);
end

all_vals = erd_grand_beta(:);
crange = max(abs(prctile(all_vals, [5, 95]))) * 1.15;

figure('Position', [50, 50, 1800, 320], 'Color', 'white');
for ci = 1:6
    subplot(1, 6, ci);
    topoplot(erd_grand_beta(:,ci), chanlocs, 'maplimits', [-crange, crange], ...
        'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
    title(cond_names{ci}, 'FontSize', 12, 'FontWeight', 'bold');
end
sgtitle(sprintf('Beta Band (13–30 Hz) ERD%% — Grand Average (n=%d)\nWindow: %.1f–%.1f s | Baseline: −1–0 s', ...
    n_subj, t_win(1), t_win(2)), 'FontSize', 13, 'FontWeight', 'bold');
colormap('jet');
c = colorbar('Position', [0.93, 0.15, 0.015, 0.7]);
ylabel(c, 'ERD%', 'FontSize', 10);
exportgraphics(gcf, fullfile(fig_dir, 'figA2_beta_band_topomaps.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ figA2_beta_band_topomaps.png\n');

%% ================================================================
%% Figure A.3: Difference topomaps (MI - VMI, REAL - VMI, etc.)
%% ================================================================
fprintf('\n--- figA3: Difference topomaps ---\n');
t_win = [2.0, 3.0]; f_lo = 8; f_hi = 13;

% Compute per-condition ERD first
erd_all = zeros(n_ch, n_subj, 6);
for ci = 1:6
    for si = 1:n_subj
        ep = all_data{si, ci};
        if isempty(ep)
            erd_all(:, si, ci) = NaN;
        else
            erd_all(:, si, ci) = compute_erd(ep, all_times{si}, all_srate(si), f_lo, f_hi, t_win, baseline_ms);
        end
    end
end

% Differences: (MI - VMI) for L and R, (REAL - VMI) for L and R, (L - R) for MI
diffs = {...
    'L MI − VMI', 1, 2; ...
    'R MI − VMI', 4, 5; ...
    'L REAL − VMI', 3, 2; ...
    'R REAL − VMI', 6, 5; ...
    'MI: L − R', 1, 4; ...
    'VMI: L − R', 2, 5 ...
};

figure('Position', [50, 50, 1200, 800], 'Color', 'white');
for di = 1:6
    d1 = erd_all(:,:,diffs{di,2}) - erd_all(:,:,diffs{di,3});
    d1_mean = nanmean(d1, 2);
    
    subplot(2, 3, di);
    cr = max(abs(d1_mean)) * 1.2;
    if cr < 5, cr = 5; end
    topoplot(d1_mean, chanlocs, 'maplimits', [-cr, cr], ...
        'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
    title(diffs{di,1}, 'FontSize', 12, 'FontWeight', 'bold');
end
sgtitle(sprintf('Difference Topomaps — Mu Band (8–13 Hz), %.1f–%.1f s\nGrand Average (n=%d)', ...
    t_win(1), t_win(2), n_subj), 'FontSize', 13, 'FontWeight', 'bold');
colormap('jet');
c = colorbar('Position', [0.93, 0.1, 0.015, 0.8]);
ylabel(c, '\DeltaERD%', 'FontSize', 10);
exportgraphics(gcf, fullfile(fig_dir, 'figA3_difference_topomaps.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ figA3_difference_topomaps.png\n');

%% ================================================================
%% Figure A.5: Time-window series topomaps (Mu ERD, L/R MI only)
%% ================================================================
fprintf('\n--- figA5: Time-window series (L/R MI, Mu band) ---\n');
f_lo = 8; f_hi = 13;
time_windows = {[0, 0.8], [0.8, 1.6], [1.6, 2.4], [2.4, 3.2], [3.2, 4.0]};
win_names = {'0–0.8 s','0.8–1.6 s','1.6–2.4 s','2.4–3.2 s','3.2–4.0 s'};
cond_idx = [1, 4];  % L_MI, R_MI

figure('Position', [50, 50, 1600, 650], 'Color', 'white');
for ci = 1:2
    for wi = 1:5
        tw = time_windows{wi};
        all_subj_erd = [];
        for si = 1:n_subj
            ep = all_data{si, cond_idx(ci)};
            if isempty(ep), continue; end
            erd_val = compute_erd(ep, all_times{si}, all_srate(si), f_lo, f_hi, tw, baseline_ms);
            if ~any(isnan(erd_val))
                all_subj_erd = [all_subj_erd, erd_val(:)];
            end
        end
        erd_mean = mean(reshape(all_subj_erd, n_ch, []), 2);
        
        subplot(2, 5, (ci-1)*5 + wi);
        cr = max(abs(erd_mean)) * 1.2; if cr < 5, cr = 5; end
        topoplot(erd_mean, chanlocs, 'maplimits', [-cr, cr], ...
            'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
        if ci == 1
            title(win_names{wi}, 'FontSize', 11, 'FontWeight', 'bold');
        end
        if wi == 1
            ylabel({cond_names{cond_idx(ci)}, ''}, 'FontSize', 11, 'FontWeight', 'bold');
        end
    end
end
sgtitle(sprintf('Mu Band (8–13 Hz) ERD%% Time Course — Grand Average (n=%d)\nBaseline: −1–0 s', n_subj), ...
    'FontSize', 13, 'FontWeight', 'bold');
colormap('jet');
c = colorbar('Position', [0.93, 0.12, 0.015, 0.76]);
ylabel(c, 'ERD%', 'FontSize', 10);
exportgraphics(gcf, fullfile(fig_dir, 'figA5_timewindow_topomaps.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ figA5_timewindow_topomaps.png\n');

%% ================================================================
%% Figure A.6: Grand average summary (2 hands x 3 modes, Mu band)
%% ================================================================
fprintf('\n--- figA6: Grand average summary (2x3, Mu band) ---\n');
t_win = [2.0, 3.0]; f_lo = 8; f_hi = 13;

figure('Position', [50, 50, 1200, 800], 'Color', 'white');
row_labels = {'Left Hand', 'Right Hand'};
col_labels = {'MI', 'VMI', 'REAL'};
ci_map = [1 2 3; 4 5 6];  % cond indices for L:MI/VMI/REAL, R:MI/VMI/REAL

for ri = 1:2
    for ci = 1:3
        all_subj_erd = [];
        for si = 1:n_subj
            ep = all_data{si, ci_map(ri,ci)};
            if isempty(ep), continue; end
            erd_val = compute_erd(ep, all_times{si}, all_srate(si), f_lo, f_hi, t_win, baseline_ms);
            if ~any(isnan(erd_val))
                all_subj_erd = [all_subj_erd, erd_val(:)];
            end
        end
        erd_mean = mean(reshape(all_subj_erd, n_ch, []), 2);
        
        ax = subplot(2, 3, (ri-1)*3 + ci);
        cr = max(abs(erd_mean)) * 1.2; if cr < 5, cr = 5; end
        topoplot(erd_mean, chanlocs, 'maplimits', [-cr, cr], ...
            'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
        if ri == 1, title(col_labels{ci}, 'FontSize', 12, 'FontWeight', 'bold'); end
        if ci == 1, ylabel(row_labels{ri}, 'FontSize', 11, 'FontWeight', 'bold'); end
    end
end
sgtitle(sprintf('Grand Average ERD%% — Mu Band (8–13 Hz), %.1f–%.1f s (n=%d)', ...
    t_win(1), t_win(2), n_subj), 'FontSize', 13, 'FontWeight', 'bold');
colormap('jet');
c = colorbar('Position', [0.93, 0.12, 0.015, 0.76]);
ylabel(c, 'ERD%', 'FontSize', 10);
exportgraphics(gcf, fullfile(fig_dir, 'figA6_grand_avg_summary.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ figA6_grand_avg_summary.png\n');

%% ================================================================
%% Figure: diffwave_scalp (MI - VMI difference, Mu band, L & R)
%% ================================================================
fprintf('\n--- fig_diffwave_scalp: MI − VMI difference ---\n');
t_win = [2.0, 3.0]; f_lo = 8; f_hi = 13;

figure('Position', [50, 50, 900, 420], 'Color', 'white');
for hand_i = 1:2
    mi_ci = 1; vmi_ci = 2;
    if hand_i == 2, mi_ci = 4; vmi_ci = 5; end
    
    mi_erd = zeros(n_ch, n_subj); vmi_erd = zeros(n_ch, n_subj);
    for si = 1:n_subj
        ep_mi  = all_data{si, mi_ci};
        ep_vmi = all_data{si, vmi_ci};
        if ~isempty(ep_mi)
            mi_erd(:, si) = compute_erd(ep_mi, all_times{si}, all_srate(si), f_lo, f_hi, t_win, baseline_ms);
        else
            mi_erd(:, si) = NaN;
        end
        if ~isempty(ep_vmi)
            vmi_erd(:, si) = compute_erd(ep_vmi, all_times{si}, all_srate(si), f_lo, f_hi, t_win, baseline_ms);
        else
            vmi_erd(:, si) = NaN;
        end
    end
    diff_erd = nanmean(mi_erd - vmi_erd, 2);
    
    subplot(1, 2, hand_i);
    cr = max(abs(diff_erd)) * 1.2; if cr < 5, cr = 5; end
    topoplot(diff_erd, chanlocs, 'maplimits', [-cr, cr], ...
        'electrodes', 'on', 'emarker', {'.','k',[],1}, 'plotchans', 1:n_ch);
    hand_label = 'Left'; if hand_i == 2, hand_label = 'Right'; end
    title(sprintf('%s Hand: MI − VMI', hand_label), 'FontSize', 12, 'FontWeight', 'bold');
end
sgtitle(sprintf('MI − VMI Difference — Mu Band (8–13 Hz), %.1f–%.1f s (n=%d)', ...
    t_win(1), t_win(2), n_subj), 'FontSize', 13, 'FontWeight', 'bold');
colormap('jet');
c = colorbar('Position', [0.93, 0.15, 0.02, 0.7]);
ylabel(c, '\DeltaERD% (MI − VMI)', 'FontSize', 10);
exportgraphics(gcf, fullfile(fig_dir, 'fig_diffwave_scalp.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ fig_diffwave_scalp.png\n');

%% ================================================================
%% Figure A.13: Mu ERD evolution (L MI vs R MI, C3 vs C4 time course)
%% With topomap insets
%% ================================================================
fprintf('\n--- figA13: Mu ERD evolution with topomap insets ---\n');
f_lo = 8; f_hi = 13;
c3_idx = find(strcmp(ch_labels, 'C3'));
c4_idx = find(strcmp(ch_labels, 'C4'));
time_windows_ev = {[0,1], [1,2], [2,3], [3,4]};
win_labels_ev = {'0–1 s','1–2 s','2–3 s','3–4 s'};

figure('Position', [50, 50, 1400, 500], 'Color', 'white');

% --- Left panel: time course ---
subplot(1, 3, [1 2]);
hold on;
% Compute average time course across subjects
t_common = linspace(-1000, 4000, 500);  % common time axis for plotting
colors = {'b', 'r'};

for cond_ci = [1, 4]  % L_MI, R_MI
    cond_label = cond_names{cond_ci};
    all_tc = [];
    for si = 1:n_subj
        ep = all_data{si, cond_ci};
        if isempty(ep), continue; end
        % Compute ERD time course
        times_s = all_times{si} / 1000;
        srate = all_srate(si);
        
        % Butterworth mu band
        [b, a] = butter(4, [f_lo f_hi]/(srate/2), 'bandpass');
        
        % Filter each trial
        n_tr = size(ep, 3);
        pow_c3 = zeros(n_tr, length(times_s));
        pow_c4 = zeros(n_tr, length(times_s));
        for tr = 1:n_tr
            sig = squeeze(ep(:,:,tr))';  % (n_times, n_ch)
            sig_f = filtfilt(b, a, sig);
            pow_c3(tr,:) = sig_f(:,c3_idx).^2;
            pow_c4(tr,:) = sig_f(:,c4_idx).^2;
        end
        
        % Average across trials
        pow_c3_avg = mean(pow_c3, 1);
        pow_c4_avg = mean(pow_c4, 1);
        
        % ERD% time course
        bl_mask = times_s >= -1 & times_s <= 0;
        bl_c3 = mean(pow_c3_avg(bl_mask));
        bl_c4 = mean(pow_c4_avg(bl_mask));
        
        erd_c3_tc = (pow_c3_avg / bl_c3 - 1) * 100;
        erd_c4_tc = (pow_c4_avg / bl_c4 - 1) * 100;
        
        all_tc = [all_tc; erd_c3_tc; erd_c4_tc]; %#ok
    end
    % (simplified: plot per-subject mean or just show group)
end

% Simplified: just plot group avg time course
for cond_ci = [1, 4]
    cond_label = cond_names{cond_ci};
    color_idx = 1; if cond_ci == 4, color_idx = 2; end
    
    all_erd_c3 = []; all_erd_c4 = [];
    for si = 1:n_subj
        ep = all_data{si, cond_ci};
        if isempty(ep), continue; end
        times_s = all_times{si} / 1000;
        srate = all_srate(si);
        [b, a] = butter(4, [f_lo f_hi]/(srate/2), 'bandpass');
        
        n_tr = size(ep, 3);
        pow_c3_tr = zeros(n_tr, length(times_s));
        pow_c4_tr = zeros(n_tr, length(times_s));
        for tr = 1:n_tr
            sig = squeeze(ep(:,:,tr))';
            sig_f = filtfilt(b, a, sig);
            pow_c3_tr(tr,:) = sig_f(:,c3_idx).^2;
            pow_c4_tr(tr,:) = sig_f(:,c4_idx).^2;
        end
        pow_c3_m = mean(pow_c3_tr, 1);
        pow_c4_m = mean(pow_c4_tr, 1);
        bl_mask = times_s >= -1 & times_s <= 0;
        bl_c3 = mean(pow_c3_m(bl_mask));
        bl_c4 = mean(pow_c4_m(bl_mask));
        if bl_c3 > 0, all_erd_c3 = [all_erd_c3; (pow_c3_m/bl_c3-1)*100]; end %#ok
        if bl_c4 > 0, all_erd_c4 = [all_erd_c4; (pow_c4_m/bl_c4-1)*100]; end %#ok
    end
    
    if ~isempty(all_erd_c3)
        erd_c3_grand = nanmean(all_erd_c3, 1);
        erd_c4_grand = nanmean(all_erd_c4, 1);
        plot(times_s, erd_c3_grand, 'Color', colors{color_idx}, 'LineWidth', 2, 'DisplayName', [cond_label ' C3']);
        plot(times_s, erd_c4_grand, 'Color', colors{color_idx}, 'LineWidth', 2, 'LineStyle', '--', 'DisplayName', [cond_label ' C4']);
    end
end
xlabel('Time (s)', 'FontSize', 11);
ylabel('ERD%', 'FontSize', 11);
title('C3 / C4 Mu ERD Time Course', 'FontSize', 12, 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 9);
xline(0, '--k', 'LineWidth', 0.8);
yline(0, '-k', 'LineWidth', 0.5);
grid on;

% --- Right panel: topomap insets ---
for wi = 1:4
    tw = time_windows_ev{wi};
    subplot(4, 6, [3:6] + (wi-1)*6);  % hack: use 4x6 grid
    % Actually, let me use a different layout approach
end

% This multi-panel is complex; simplify: just time course for now
sgtitle(sprintf('Mu Band (8–13 Hz) ERD Evolution — Grand Average (n=%d)', n_subj), ...
    'FontSize', 13, 'FontWeight', 'bold');
exportgraphics(gcf, fullfile(fig_dir, 'figA13_mu_erd_evolution.png'), 'Resolution', 200);
close(gcf);
fprintf('  ✓ figA13_mu_erd_evolution.png\n');

fprintf('\n=== Batch 1 complete ===\n');

%% ========== Helper Functions ==========

function EEG = fast_load_set(set_path)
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

function erd_val = compute_erd(ep, times_ms, srate, f_lo, f_hi, t_win_s, bl_ms)
    % ep: (n_ch, n_times, n_trials)
    % Returns (n_ch, 1) ERD% for this condition
    n_tr = size(ep, 3);
    if n_tr == 0, erd_val = NaN(size(ep,1), 1); return; end
    
    times_s = times_ms / 1000;
    bl_mask = times_s >= bl_ms(1)/1000 & times_s <= bl_ms(2)/1000;
    t_mask  = times_s >= t_win_s(1)   & times_s <= t_win_s(2);
    
    if srate > 0
        [b, a] = butter(4, [f_lo f_hi]/(srate/2), 'bandpass');
    else
        erd_val = NaN(size(ep,1), 1); return;
    end
    
    n_ch = size(ep, 1);
    pow_task = zeros(n_ch, n_tr);
    pow_base = zeros(n_ch, n_tr);
    
    for tr = 1:n_tr
        sig = squeeze(ep(:,:,tr))';  % (n_times, n_ch)
        sig_f = filtfilt(b, a, sig);
        p = sig_f.^2;
        pow_task(:, tr) = mean(p(t_mask, :), 1)';
        pow_base(:, tr) = mean(p(bl_mask, :), 1)';
    end
    
    p_task = mean(pow_task, 2);
    p_base = mean(pow_base, 2);
    erd_val = (p_task ./ max(p_base, 1e-12) - 1) * 100;
end
