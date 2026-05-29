% QC plot for sub001 FC2 bad-channel decision.
% This script reloads sub001 raw data, reproduces preprocessing until just before
% and after clean_rawdata/interpolation, then plots FC2 vs neighboring channels.

clear; clc;
project_dir = '/Users/yuwan/code/eeg';
raw_dir     = fullfile(project_dir, 'Test_data_verify');
out_root    = fullfile(project_dir, 'derivatives', 'eeglab');
qc_dir      = fullfile(out_root, 'qc');
log_dir     = fullfile(out_root, 'logs');
if ~exist(qc_dir, 'dir'); mkdir(qc_dir); end
if ~exist(log_dir, 'dir'); mkdir(log_dir); end

subj = 'sub001';
log_file = fullfile(log_dir, [subj '_FC2_qc_log.txt']);
diary(log_file);
fprintf('=== FC2 QC for %s at %s ===\n', subj, datestr(now));

addpath('/Users/yuwan/Documents/MATLAB/eeglab');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

% Reproduce preprocessing up to high-pass.
EEG = pop_loadbv(raw_dir, [subj '.vhdr']);
EEG = eeg_checkset(EEG);
if abs(EEG.srate - 500) > 1e-6
    EEG = pop_resample(EEG, 500);
    EEG = eeg_checkset(EEG);
end
rm_present = intersect({'x_dir','y_dir','z_dir'}, {EEG.chanlocs.labels}, 'stable');
if ~isempty(rm_present)
    EEG = pop_select(EEG, 'nochannel', rm_present);
    EEG = eeg_checkset(EEG);
end
eeglab_dir = fileparts(which('eeglab'));
chanloc_file = fullfile(eeglab_dir, 'functions', 'supportfiles', 'Standard-10-5-Cap385_witheog.elp');
EEG = pop_chanedit(EEG, 'lookup', chanloc_file);
EEG = eeg_checkset(EEG);
orig_chanlocs = EEG.chanlocs;
EEG_hp = pop_eegfiltnew(EEG, 'locutoff', 1);
EEG_hp = eeg_checkset(EEG_hp);

% Clean with exactly the pilot parameters.
labels_before = {EEG_hp.chanlocs.labels};
EEG_clean = clean_artifacts(EEG_hp, ...
    'FlatlineCriterion', 5, ...
    'ChannelCriterion', 0.8, ...
    'LineNoiseCriterion', 4, ...
    'Highpass', 'off', ...
    'BurstCriterion', 20, ...
    'WindowCriterion', 'off', ...
    'BurstRejection', 'off');
EEG_clean = eeg_checkset(EEG_clean);
labels_after = {EEG_clean.chanlocs.labels};
bad_channels = setdiff(labels_before, labels_after, 'stable');
fprintf('Bad channels detected: %s\n', strjoin(bad_channels, ', '));

EEG_interp = EEG_clean;
if EEG_interp.nbchan < numel(orig_chanlocs)
    EEG_interp = pop_interp(EEG_interp, orig_chanlocs, 'spherical');
    EEG_interp = eeg_checkset(EEG_interp);
end

% Channel indices.
labels_hp = {EEG_hp.chanlocs.labels};
labels_interp = {EEG_interp.chanlocs.labels};
idx_fc2_hp = find(strcmpi(labels_hp, 'FC2'));
idx_fc2_interp = find(strcmpi(labels_interp, 'FC2'));
assert(~isempty(idx_fc2_hp), 'FC2 not found in high-pass data');
assert(~isempty(idx_fc2_interp), 'FC2 not found in interpolated data');

neighbor_names = {'FC1','FC6','Fz','F4','Cz','C4'};
neigh_idx = [];
neigh_labels = {};
for i = 1:numel(neighbor_names)
    idx = find(strcmpi(labels_hp, neighbor_names{i}));
    if ~isempty(idx)
        neigh_idx(end+1) = idx; %#ok<SAGROW>
        neigh_labels{end+1} = labels_hp{idx}; %#ok<SAGROW>
    end
end
fprintf('Neighbor channels used: %s\n', strjoin(neigh_labels, ', '));

% Robust time-domain diagnostic: select several windows across recording.
fs = EEG_hp.srate;
win_sec = 10;
starts_sec = [20, 120, 240, 360, 480];
starts_sec = starts_sec(starts_sec + win_sec < EEG_hp.pnts/fs);

fc2 = double(EEG_hp.data(idx_fc2_hp, :));
fc2_interp = double(EEG_interp.data(idx_fc2_interp, :));
neigh = double(EEG_hp.data(neigh_idx, :));
neigh_mean = mean(neigh, 1);

% Correlation with neighbor mean in 5s windows.
win = round(5*fs);
step = round(5*fs);
num_win = floor((numel(fc2)-win)/step)+1;
corrs = nan(1,num_win);
rms_fc2 = nan(1,num_win);
rms_neigh = nan(1,num_win);
for w = 1:num_win
    ix = (w-1)*step + (1:win);
    a = fc2(ix)'; b = neigh_mean(ix)';
    if std(a) > 0 && std(b) > 0
        c = corrcoef(a,b);
        corrs(w) = c(1,2);
    end
    rms_fc2(w) = rms(a);
    rms_neigh(w) = rms(b);
end
fprintf('FC2 vs neighbor mean correlation: median=%.3f, p10=%.3f, p90=%.3f\n', median(corrs,'omitnan'), prctile(corrs,10), prctile(corrs,90));
fprintf('RMS ratio FC2/neigh_mean: median=%.3f, p90=%.3f\n', median(rms_fc2./rms_neigh,'omitnan'), prctile(rms_fc2./rms_neigh,90));

% Spectral density using a small built-in Welch implementation.
% Avoid pwelch/periodogram because Signal Processing Toolbox may be absent.
[pxx_fc2,f] = local_basic_welch(fc2, fs, 4, 2);
[pxx_nei,~] = local_basic_welch(neigh_mean, fs, 4, 2);
[pxx_int,~] = local_basic_welch(fc2_interp, fs, 4, 2);

% Plot.
fig = figure('Visible','off','Color','w','Position',[100 100 1600 1100]);
tiledlayout(3,2,'Padding','compact','TileSpacing','compact');

nexttile;
plot((0:num_win-1)*5, corrs, 'k-', 'LineWidth', 1); hold on;
yline(0.8, 'r--', 'ChannelCriterion 0.8');
yline(median(corrs,'omitnan'), 'b--', 'median');
xlabel('Time (s)'); ylabel('corr(FC2, neighbor mean)');
title('FC2 local correlation diagnostic'); grid on; ylim([-1 1]);

nexttile;
plot((0:num_win-1)*5, rms_fc2./rms_neigh, 'm-', 'LineWidth', 1); hold on;
yline(median(rms_fc2./rms_neigh,'omitnan'), 'b--', 'median');
xlabel('Time (s)'); ylabel('RMS ratio');
title('FC2 RMS / neighbor mean RMS'); grid on;

for k = 1:min(numel(starts_sec),3)
    nexttile;
    st = round(starts_sec(k)*fs)+1;
    ix = st:(st+round(win_sec*fs)-1);
    tt = (0:numel(ix)-1)/fs;
    plot(tt, fc2(ix), 'r-', 'LineWidth', 0.8); hold on;
    plot(tt, neigh_mean(ix), 'k-', 'LineWidth', 0.8);
    plot(tt, fc2_interp(ix), 'b-', 'LineWidth', 0.8);
    xlabel('Time in window (s)'); ylabel('\muV');
    title(sprintf('Time window %.0f-%.0fs', starts_sec(k), starts_sec(k)+win_sec));
    legend({'FC2 original HP','Neighbor mean','FC2 interpolated'}, 'Location','best');
    grid on;
end

nexttile;
fmask = f <= 80;
plot(f(fmask), 10*log10(pxx_fc2(fmask)), 'r-', 'LineWidth', 1); hold on;
plot(f(fmask), 10*log10(pxx_nei(fmask)), 'k-', 'LineWidth', 1);
plot(f(fmask), 10*log10(pxx_int(fmask)), 'b-', 'LineWidth', 1);
xline(50, 'r--', '50 Hz');
xlabel('Frequency (Hz)'); ylabel('Power/Frequency (dB/Hz)');
title('PSD comparison');
legend({'FC2 original HP','Neighbor mean','FC2 interpolated'}, 'Location','best');
grid on;

png_file = fullfile(qc_dir, [subj '_FC2_bad_channel_QC.png']);
exportgraphics(fig, png_file, 'Resolution', 150);
close(fig);
fprintf('Saved QC figure: %s\n', png_file);

% Save metrics CSV.
csv_file = fullfile(log_dir, [subj '_FC2_qc_metrics.csv']);
fid = fopen(csv_file, 'w');
fprintf(fid, 'metric,value\n');
fprintf(fid, 'corr_median,%.6f\n', median(corrs,'omitnan'));
fprintf(fid, 'corr_p10,%.6f\n', prctile(corrs,10));
fprintf(fid, 'corr_p90,%.6f\n', prctile(corrs,90));
fprintf(fid, 'rms_ratio_median,%.6f\n', median(rms_fc2./rms_neigh,'omitnan'));
fprintf(fid, 'rms_ratio_p90,%.6f\n', prctile(rms_fc2./rms_neigh,90));
fprintf(fid, 'bad_channels_detected,%s\n', strjoin(bad_channels, ';'));
fclose(fid);
fprintf('Saved metrics: %s\n', csv_file);

fprintf('=== FC2 QC finished at %s ===\n', datestr(now));
diary off;

function [pxx, f] = local_basic_welch(x, fs, win_sec, overlap_sec)
    x = double(x(:));
    x = x - mean(x, 'omitnan');
    win_len = round(win_sec * fs);
    overlap = round(overlap_sec * fs);
    step = win_len - overlap;
    nfft = 2^nextpow2(win_len);
    if numel(x) < win_len
        win_len = numel(x);
        step = win_len;
        nfft = 2^nextpow2(win_len);
    end
    % Hann window without Signal Processing Toolbox.
    n = (0:win_len-1)';
    win = 0.5 - 0.5*cos(2*pi*n/(win_len-1));
    scale = fs * sum(win.^2);
    starts = 1:step:(numel(x)-win_len+1);
    acc = zeros(nfft/2+1,1);
    used = 0;
    for s = starts
        seg = x(s:s+win_len-1);
        seg = seg - mean(seg, 'omitnan');
        X = fft(seg .* win, nfft);
        P2 = (abs(X).^2) / scale;
        P1 = P2(1:nfft/2+1);
        if numel(P1) > 2
            P1(2:end-1) = 2*P1(2:end-1);
        end
        acc = acc + P1;
        used = used + 1;
    end
    if used == 0
        pxx = nan(nfft/2+1,1);
    else
        pxx = acc / used;
    end
    f = (0:nfft/2)' * fs / nfft;
end
