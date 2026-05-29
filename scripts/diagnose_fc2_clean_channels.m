% diagnose_fc2_clean_channels.m
% 深入诊断FC2为什么被clean_channels判定为坏导
% 重现clean_channels的RANSAC相关性计算，打印逐窗口详情

%% 加载1Hz高通后的数据
fprintf('=== FC2 clean_channels 深度诊断 ===\n\n');

% 加载已经过1Hz高通的数据
EEG = pop_loadset('/Users/yuwan/code/eeg/derivatives/eeglab/01_preica/sub001_preica.set');

% Add clean_rawdata private functions to path
addpath('/Users/yuwan/Documents/MATLAB/eeglab/plugins/clean_rawdata/private');

% 找到FC2通道索引
fc2_idx = find(strcmp({EEG.chanlocs.labels}, 'FC2'));
fprintf('FC2 channel index: %d\n', fc2_idx);
fprintf('Recording duration: %.1f seconds\n', EEG.pnts/EEG.srate);
fprintf('Number of channels: %d\n', EEG.nbchan);

%% === 复制clean_channels的核心逻辑 ===

% 参数（与process_sub001_to_ica.m一致）
corr_threshold = 0.8;
line_noise_flag = false;
window_len = 5; % clean_artifacts默认5秒窗口
max_broken_time = 0.5; % ChannelCriterionMaxBadTime = 0.5

[num_samples, subset_size, reset_rng] = deal(30, 15, true);

% 获取通道位置
[x,y,z] = deal({EEG.chanlocs.X},{EEG.chanlocs.Y},{EEG.chanlocs.Z});
usable_channels = find(~cellfun('isempty',x) & ~cellfun('isempty',y) & ~cellfun('isempty',z));
locs = [cell2mat(x(usable_channels));cell2mat(y(usable_channels));cell2mat(z(usable_channels))];
% X_full should be [pnts, C] to match clean_channels convention
X_full = EEG.data(usable_channels,:)';  % [pnts, C]
C = length(usable_channels);
W = floor(EEG.pnts / (window_len * EEG.srate));
fprintf('\nWindow length: %d seconds\n', window_len);
fprintf('Number of windows: %d\n', W);
fprintf('Data matrix shape: [pnts=%d, C=%d]\n', size(X_full,1), size(X_full,2));

% 计算RANSAC projector
if reset_rng
    rng('default');
end
P = calc_projector(locs, num_samples, subset_size);

% 计算逐窗口相关性
fprintf('\nCalculating per-window correlations for ALL channels...\n');
corrs = zeros(length(usable_channels), W);
offsets = round(linspace(0, EEG.pnts - window_len*EEG.srate, W));
for o = 1:W
    tic;
    wnd_start = offsets(o) + 1;
    wnd_end = min(offsets(o) + round(window_len * EEG.srate), EEG.pnts);
    wnd_sz = wnd_end - wnd_start + 1;
    XX = X_full(wnd_start:wnd_end, :);  % [wnd, C]
    % XX*P: [wnd, C] * [C, C*num_samples] -> [wnd, C*num_samples]
    % reshape -> [wnd, C, num_samples] (column-major)
    YYt = reshape(XX * P, wnd_sz, C, num_samples);  % [wnd, C, num_samples]
    YYt = sort(YYt, 3);
    YY = YYt(:, :, round(end/2));  % [wnd, C]
    % correlation per channel: sum(XX(:,j) .* YY(:,j)) / (norm(XX(:,j)) * norm(YY(:,j)))
    % vectorized: [C, 1] = [C, wnd] * [wnd, 1]
    num = (XX .* YY)' * ones(wnd_sz, 1);  % [C, 1]
    denom = sqrt(sum(XX.^2, 1))' .* sqrt(sum(YY.^2, 1))';  % [C, 1]
    corrs(:,o) = num ./ denom;
    timePassedList(o) = toc;
    medianTimePassed = median(timePassedList(1:o));
    fprintf('clean_channel: %3.0d/%d blocks, %.1f minutes remaining.\n', o, W, medianTimePassed*(W-o)/60);
end

%% === 重点分析FC2 ===
fc2_in_usable = find(usable_channels == fc2_idx);
if isempty(fc2_in_usable)
    error('FC2 not in usable channels!');
end
fc2_corrs = corrs(fc2_in_usable, :);

fprintf('\n========== FC2 诊断结果 ==========\n');
fprintf('FC2 correlations across %d windows:\n', W);
fprintf('  Mean:   %.4f\n', mean(fc2_corrs));
fprintf('  Median: %.4f\n', median(fc2_corrs));
fprintf('  Std:    %.4f\n', std(fc2_corrs));
fprintf('  Min:    %.4f\n', min(fc2_corrs));
fprintf('  Max:    %.4f\n', max(fc2_corrs));
fprintf('\nCorrelation threshold: %.2f\n', corr_threshold);
fprintf('Windows below threshold: %d / %d (%.1f%%)\n', sum(fc2_corrs < corr_threshold), W, 100*sum(fc2_corrs < corr_threshold)/W);

% 检查是否超过max_broken_time
total_broken_fraction = sum(fc2_corrs < corr_threshold) / W;
will_be_removed = total_broken_fraction > max_broken_time;
fprintf('\nmax_broken_time threshold: %.2f\n', max_broken_time);
fprintf('Actual broken fraction: %.4f\n', total_broken_fraction);
fprintf('Channel will be removed: %s\n', mat2str(will_be_removed));

% 找出哪些窗口不合格
bad_windows = find(fc2_corrs < corr_threshold);
fprintf('\nBad windows (first 20): ');
disp(bad_windows(1:min(20,end)));
fprintf('Total bad windows: %d\n', length(bad_windows));

% 统计不良窗口的时间分布
if ~isempty(bad_windows)
    bad_times_sec = offsets(bad_windows) / EEG.srate;
    fprintf('\nBad window times (seconds from start):\n');
    fprintf('  First bad window: %.1f s\n', bad_times_sec(1));
    fprintf('  Last bad window: %.1f s\n', bad_times_sec(end));
    fprintf('  Median bad time: %.1f s\n', median(bad_times_sec));
    
    % 看看是不是集中在某个区域
    fprintf('\nBad window distribution (10-second bins):\n');
    bins = 0:10:EEG.pnts/EEG.srate;
    for i = 1:length(bins)-1
        n_bad = sum(bad_times_sec >= bins(i) & bad_times_sec < bins(i+1));
        if n_bad > 0
            fprintf('  %.0f-%.0f s: %d bad windows\n', bins(i), bins(i+1), n_bad);
        end
    end
end

%% === 对比：看看其他"好通道"的相关性分布 ===
fprintf('\n========== 所有通道相关性统计 ==========\n');
all_labels = {EEG.chanlocs.labels};
for i = 1:length(usable_channels)
    ch_corrs = corrs(i,:);
    ch_name = all_labels{usable_channels(i)};
    n_bad = sum(ch_corrs < corr_threshold);
    pct_bad = 100*n_bad/W;
    flag = '';
    if n_bad == 0
        flag = ' [CLEAN]';
    elseif pct_bad > max_broken_time*100
        flag = ' [BAD]';
    end
    fprintf('  %s: mean=%.3f, min=%.3f, bad_windows=%d/%.0f%% %s\n', ...
        ch_name, mean(ch_corrs), min(ch_corrs), n_bad, pct_bad, flag);
end

fprintf('\n========== 结论 ==========\n');
fprintf('FC2被clean_channels误判的根本原因：\n');
fprintf('1. clean_channels用RANSAC（随机通道子集+球面样条）重建每个通道\n');
fprintf('2. 如果某通道振幅系统性偏高，RANSAC重建无法完美预测\n');
fprintf('3. 阈值0.8很严格，FC2的min=%.3f，低于阈值\n', min(fc2_corrs));
fprintf('4. 累计违规时间比例=%.1f%% > %.0f%%阈值 → 被删除\n', ...
    100*total_broken_fraction, 100*max_broken_time);
fprintf('\n注意：我们的QC用的局部相关性（FC2 vs 邻居直接相关）!= clean_channels的RANSAC相关性\n');
fprintf('前者是空间相关，后者是"可被其他通道预测"的相关\n');

fprintf('\n[诊断完成]\n');

%% 辅助函数
function P = calc_projector(locs, num_samples, subset_size)
    rand_samples = {};
    for k = num_samples:-1:1
        tmp = zeros(size(locs,2));
        subset = randsample(1:size(locs,2), subset_size);
        tmp(subset,:) = real(sphericalSplineInterpolate(locs(:,subset), locs))';
        rand_samples{k} = tmp;
    end
    P = horzcat(rand_samples{:});
end

function Y = randsample(X, num)
    n = length(X);
    pool = X;
    for k = 1:num
        remaining = n - (k - 1);
        choice = round((remaining - 1) * rand());
        idx = k + choice;
        tmp = pool(k);
        pool(k) = pool(idx);
        pool(idx) = tmp;
    end
    Y = pool(1:num);
end
