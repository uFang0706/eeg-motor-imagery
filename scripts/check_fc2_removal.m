% check_fc2_removal.m
% 直接复现clean_artifacts对FC2的检测过程，找出问题根源

addpath('/Users/yuwan/Documents/MATLAB/eeglab/plugins/bva-io');
addpath('/Users/yuwan/Documents/MATLAB/eeglab/plugins/firfilt');
addpath('/Users/yuwan/Documents/MATLAB/eeglab/plugins/clean_rawdata');
addpath('/Users/yuwan/Documents/MATLAB/eeglab/plugins/clean_rawdata/private');
addpath('/Users/yuwan/Documents/MATLAB/eeglab/functions/popfunc');
addpath('/Users/yuwan/Documents/MATLAB/eeglab/functions/adminfunc');
eeglab nogui;

fprintf('=== 复现 clean_artifacts FC2 检测 ===\n\n');

%% 步骤1: 导入原始数据
EEG = pop_loadbv('/Users/yuwan/code/eeg/Test_data_verify/', 'sub001.vhdr');
fprintf('[原始] nbchan=%d, pnts=%d, srate=%.1f\n', EEG.nbchan, EEG.pnts, EEG.srate);

%% 步骤2: 删除 xyz_dir
ch_labels = {EEG.chanlocs.labels};
xyz_dirs = {'x_dir','y_dir','z_dir'};
[~,idx] = ismember(xyz_dirs, ch_labels);
EEG = pop_select(EEG, 'nochannel', idx(idx>0));
fprintf('[删xyz] nbchan=%d\n', EEG.nbchan);

%% 步骤3: 加载电极坐标
EEG = pop_chanedit(EEG, 'lookup', '/Users/yuwan/Documents/MATLAB/eeglab/functions/supportfiles/Standard-10-5-Cap385_witheog.elp');
fprintf('[电极] %d 通道加载完成\n', EEG.nbchan);

%% 步骤4: 1Hz 高通
EEG = pop_eegfiltnew(EEG, 'locutoff', 1);
fprintf('[1Hz HP] 完成\n');

%% 步骤5: 检查 FC2 和相邻通道的统计量
fc2_idx = find(strcmp({EEG.chanlocs.labels}, 'FC2'));
fc1_idx = find(strcmp({EEG.chanlocs.labels}, 'FC1'));
fcz_idx = find(strcmp({EEG.chanlocs.labels}, 'Fz'));
f4_idx = find(strcmp({EEG.chanlocs.labels}, 'F4'));
cz_idx = find(strcmp({EEG.chanlocs.labels}, 'Cz'));

fprintf('\n=== 1Hz HP 后各通道统计 ===\n');
ch_names = {EEG.chanlocs.labels};
for c = 1:EEG.nbchan
    d = EEG.data(c,:);
    rms_val = sqrt(mean(d.^2));
    max_val = max(abs(d));
    std_val = std(d);
    fprintf('  %s: RMS=%8.2f  Max=%8.2f  Std=%8.2f\n', ch_names{c}, rms_val, max_val, std_val);
end

%% 步骤6: 直接调用 clean_channels（不做ASR）
fprintf('\n=== clean_channels 单独测试（ChannelCriterion=0.8） ===\n');
% 参数: signal, corr_threshold, noise_threshold, window_len, max_broken_time, num_samples
[EEG_clean, removed] = clean_channels(EEG, 0.8, 0, [], 0.5, 30, 15);
fprintf('被删除的通道: %s\n', strjoin(removed, ', '));
fprintf('删除前通道数: %d, 删除后: %d\n', EEG.nbchan, EEG_clean.nbchan);

% 检查剩余通道
remaining = {EEG_clean.chanlocs.labels};
fprintf('\n剩余通道 (%d): %s\n', length(remaining), strjoin(remaining, ', '));

%% 步骤7: 看看 clean_channels 内部对 FC2 的逐窗口相关性
fprintf('\n=== 深入: clean_channels 对 FC2 的逐窗口判定 ===\n');
% 重新跑一遍 clean_channels 的核心算法，输出每窗口详情

[x,y,z] = deal({EEG.chanlocs.X},{EEG.chanlocs.Y},{EEG.chanlocs.Z});
usable_channels = find(~cellfun('isempty',x) & ~cellfun('isempty',y) & ~cellfun('isempty',z));
locs = [cell2mat(x(usable_channels));cell2mat(y(usable_channels));cell2mat(z(usable_channels))];
X = EEG.data(usable_channels,:)';  % [pnts, C]
C = length(usable_channels);
window_len = 5 * round(EEG.srate);  % 5秒窗口
S = size(X,1);

num_samples = 30;
subset_size = 15;
rng('default');

% 计算 projector
P = calc_projector(locs, num_samples, subset_size);

% 逐窗口计算相关性
offsets = 1:window_len:S-window_len;
W = length(offsets);
wnd = 0:window_len-1;

corrs = zeros(length(usable_channels), W);
for o = 1:W
    XX = double(X(offsets(o)+wnd, :));  % [wnd, C]
    YYraw = XX * P;  % [wnd, C*num_samples]
    YYraw = reshape(YYraw, window_len, C, num_samples);
    YY = sort(YYraw, 3);
    YY = YY(:, :, round(end/2));
    % 逐通道相关性
    for ch = 1:C
        r = sum(XX(:,ch) .* YY(:,ch)) / (norm(XX(:,ch)) * norm(YY(:,ch)));
        corrs(ch, o) = r;
    end
end

% FC2 详情
fc2_usable_idx = find(usable_channels == fc2_idx);
fc2_corrs = corrs(fc2_usable_idx, :);
fprintf('FC2 逐窗口相关性:\n');
fprintf('  均值=%.4f, 中位数=%.4f, 最小值=%.4f, 最大值=%.4f\n', ...
    mean(fc2_corrs), median(fc2_corrs), min(fc2_corrs), max(fc2_corrs));
fprintf('  < 0.8 的窗口数: %d / %d (%.1f%%)\n', sum(fc2_corrs < 0.8), W, 100*sum(fc2_corrs < 0.8)/W);
fprintf('  累计违规时间比例: %.4f (阈值=0.5)\n', sum(fc2_corrs < 0.8) / W);

% 统计所有通道
fprintf('\n=== 所有通道 clean_channels 违规情况 ===\n');
ch_labels_usable = ch_names(usable_channels);
for ch = 1:C
    c_corrs = corrs(ch, :);
    n_bad = sum(c_corrs < 0.8);
    frac_bad = n_bad / W;
    status = 'OK';
    if frac_bad > 0.5, status = 'REMOVED'; end
    fprintf('  %s: min_corr=%.3f, bad_windows=%d/%.0f%%  [%s]\n', ...
        ch_labels_usable{ch}, min(c_corrs), n_bad, 100*frac_bad, status);
end

fprintf('\n[完成]\n');
