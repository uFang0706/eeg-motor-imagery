% diagnose_fc2_path_b.m
% Reproduce clean_channels behavior on the real raw->HP1 path and inspect why FC2 is removed.

clear; clc;
addpath('/Users/yuwan/Documents/MATLAB/eeglab');
addpath('/Users/yuwan/code/eeg/scripts');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<NASGU,ASGLU>

fprintf('=== Path B / FC2 RANSAC diagnosis ===\n');

% Build the same input that clean_artifacts sees in the real pipeline.
EEG = pop_loadbv('/Users/yuwan/code/eeg/Test_data_verify', 'sub001.vhdr');
labels = {EEG.chanlocs.labels};
rm_present = intersect({'x_dir','y_dir','z_dir'}, labels, 'stable');
if ~isempty(rm_present)
    EEG = pop_select(EEG, 'nochannel', rm_present);
end
chanloc_file = fullfile(fileparts(which('eeglab')), 'functions', 'supportfiles', 'Standard-10-5-Cap385_witheog.elp');
EEG = pop_chanedit(EEG, 'lookup', chanloc_file);
EEG = pop_eegfiltnew(EEG, 'locutoff', 1);
EEG = eeg_checkset(EEG);

corr_threshold = 0.8;
noise_threshold = 4;
window_len_sec = 5;
max_broken_time = 0.5;
num_samples = 50;
subset_size = 0.25;
reset_rng = true;

subset_size = round(subset_size * size(EEG.data,1));
subset_size = max(1, min(subset_size, size(EEG.data,1)));

if max_broken_time > 0 && max_broken_time < 1
    max_broken_time_samples = size(EEG.data,2) * max_broken_time;
else
    max_broken_time_samples = round(EEG.srate) * max_broken_time;
end

signal_data = double(EEG.data);
[C,S] = size(signal_data);
window_len = window_len_sec * round(EEG.srate);
wnd = 0:window_len-1;
offsets = 1:window_len:S-window_len;
W = length(offsets);

if EEG.srate > 100
    B = design_fir(100,[2*[0 45 50]/EEG.srate 1],[1 1 0 0]);
    Xnoise = zeros(S, EEG.nbchan);
    for c = EEG.nbchan:-1:1
        Xnoise(:,c) = filtfilt_fast(B,1,signal_data(c,:)');
    end
    noisiness = mad_local(signal_data' - Xnoise) ./ mad_local(Xnoise,1);
    znoise = (noisiness - median(noisiness)) ./ (mad_local(noisiness,1)*1.4826);
    noise_mask = znoise > noise_threshold;
    X = Xnoise;
else
    X = signal_data';
    znoise = nan(1,C);
    noise_mask = false(1,C);
end

[x,y,z] = deal({EEG.chanlocs.X},{EEG.chanlocs.Y},{EEG.chanlocs.Z});
usable_channels = find(~cellfun('isempty',x) & ~cellfun('isempty',y) & ~cellfun('isempty',z));
locs = [cell2mat(x(usable_channels));cell2mat(y(usable_channels));cell2mat(z(usable_channels))];
X = X(:,usable_channels);
subset_size = max(1, min(subset_size, length(usable_channels)));

if reset_rng
    rng('default');
end
P = calc_projector_local(locs, num_samples, subset_size);

corrs = zeros(length(usable_channels), W);
for o = 1:W
    XX = X(offsets(o)+wnd,:);
    YY = sort(reshape(XX*P,length(wnd),length(usable_channels),num_samples),3);
    YY = YY(:,:,round(end/2));
    corrs(:,o) = sum(XX.*YY)./(sqrt(sum(XX.^2)).*sqrt(sum(YY.^2)));
end

flagged = corrs < corr_threshold;
removed_ransac = false(C,1);
removed_ransac(usable_channels) = sum(flagged,2) * window_len > max_broken_time_samples;
removed_final = removed_ransac | noise_mask';

all_labels = {EEG.chanlocs.labels};
fc2_idx = find(strcmp(all_labels, 'FC2'));
fc2_u = find(usable_channels == fc2_idx);

fprintf('nbchan=%d, usable=%d, windows=%d, subset_size=%d\n', C, length(usable_channels), W, subset_size);
fprintf('FC2 idx=%d, usable_idx=%d\n', fc2_idx, fc2_u);
fprintf('FC2 mean_corr=%.6f median=%.6f min=%.6f bad_windows=%d/%d (%.2f%%)\n', ...
    mean(corrs(fc2_u,:)), median(corrs(fc2_u,:)), min(corrs(fc2_u,:)), ...
    sum(flagged(fc2_u,:)), W, 100*sum(flagged(fc2_u,:))/W);
fprintf('FC2 znoise=%.6f noise_mask=%d removed_ransac=%d removed_final=%d\n', ...
    znoise(fc2_idx), noise_mask(fc2_idx), removed_ransac(fc2_idx), removed_final(fc2_idx));

frac_bad = sum(flagged,2) / W;
mean_corr = mean(corrs,2);
min_corr = min(corrs,[],2);
median_corr = median(corrs,2);
T = table(string(all_labels(usable_channels))', mean_corr, median_corr, min_corr, frac_bad, ...
    removed_ransac(usable_channels), noise_mask(usable_channels)', removed_final(usable_channels), ...
    'VariableNames', {'label','mean_corr','median_corr','min_corr','frac_bad','removed_ransac','noise_mask','removed_final'});
T = sortrows(T, {'removed_final','frac_bad','mean_corr'}, {'descend','descend','ascend'});
disp(T(1:min(12,height(T)),:));

% Print nearest channels to FC2 and pairwise raw correlations for intuition.
fc2_xyz = [EEG.chanlocs(fc2_idx).X; EEG.chanlocs(fc2_idx).Y; EEG.chanlocs(fc2_idx).Z];
coords = [[EEG.chanlocs(usable_channels).X]; [EEG.chanlocs(usable_channels).Y]; [EEG.chanlocs(usable_channels).Z]];
d = sqrt(sum((coords - fc2_xyz).^2,1));
[ds, order] = sort(d);
neighbor_n = min(6, numel(order));
rawX = double(EEG.data(usable_channels,:))';
fc2_raw = rawX(:,fc2_u);
fprintf('\nNearest neighbors to FC2:\n');
for i = 2:neighbor_n
    ui = order(i);
    cc = corrcoef(fc2_raw, rawX(:,ui));
    cc = cc(1,2);
    fprintf('  %s dist=%.4f rawcorr=%.4f mean_ransac=%.4f frac_bad=%.2f%% removed=%d\n', ...
        all_labels{usable_channels(ui)}, ds(i), cc, mean(corrs(ui,:)), 100*frac_bad(ui), removed_final(usable_channels(ui)));
end

out_csv = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/sub001_fc2_path_b_corrs.csv';
out_mat = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/sub001_fc2_path_b_summary.mat';
per_window = table((1:W)', offsets'/EEG.srate, corrs(fc2_u,:)', flagged(fc2_u,:)', ...
    'VariableNames', {'window_idx','start_sec','fc2_corr','fc2_flagged'});
writetable(per_window, out_csv);
save(out_mat, 'T', 'corrs', 'flagged', 'usable_channels', 'offsets', 'fc2_idx', 'fc2_u', 'znoise', 'noise_mask', 'removed_ransac', 'removed_final');
fprintf('\nSaved per-window FC2 correlations to %s\n', out_csv);
fprintf('Saved summary MAT to %s\n', out_mat);

function P = calc_projector_local(locs,num_samples,subset_size)
    rand_samples = cell(1,num_samples);
    for k = num_samples:-1:1
        tmp = zeros(size(locs,2));
        subset = randsample_local(1:size(locs,2), subset_size);
        tmp(subset,:) = real(sphericalSplineInterpolate(locs(:,subset),locs))';
        rand_samples{k} = tmp;
    end
    P = horzcat(rand_samples{:});
end

function Y = randsample_local(X,num)
    n = length(X);
    if num > n
        error('diagnose_fc2_path_b:invalid_subset_size', 'num > n');
    end
    pool = X;
    for k = 1:num
        remaining = n - (k - 1);
        choice = round((remaining - 1) * rand());
        idx = k + choice;
        temp = pool(k);
        pool(k) = pool(idx);
        pool(idx) = temp;
    end
    Y = pool(1:num);
end

function Y = mad_local(X,flag) %#ok<INUSD>
    Y = median(abs(bsxfun(@minus,X,median(X))));
end
