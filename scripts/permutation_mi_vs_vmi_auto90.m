% permutation_mi_vs_vmi_auto90.m
% Permutation test for MI_vs_VMI early_total (0-0.8s, 8-30Hz, m=4).
% Shuffles trial labels within each subject under LOSO to build null distribution.
% Standalone: no EEGLAB, no Signal Processing Toolbox.

clear; clc;

%% Config
n_shuffles = 200;
observed_bacc = 0.632;
m_eff = 4;
fs = 500;
t_start = 0.0; t_end = 0.8;

project_dir = '/Users/yuwan/code/eeg';
epoch_dir = fullfile(project_dir, 'derivatives', 'eeglab', '05_epoched');
out_dir = fullfile(project_dir, 'derivatives', 'eeglab', 'logs', 'windowed_fbcsp_auto90', 'permutation');
if ~exist(out_dir,'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

%% Load data into Trials struct
Trials = struct('subject',{},'code',{},'hand',{},'mode',{},'action',{},'data',{},'times',{},'srate',{});
fprintf('Loading subjects...\n');
for s=1:numel(subjects)
    subj = subjects{s};
    EEG = load_single_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    for tr=1:EEG.trials
        code = epoch_task_code(EEG, tr); if isnan(code), continue; end
        [hand,mode,action] = condition_factors(code);
        Trials(end+1) = struct( ...
            'subject',subj, 'code',code, 'hand',hand, 'mode',mode, 'action',action, ...
            'data',double(squeeze(EEG.data(:,:,tr))), ...
            'times',double(EEG.times), 'srate',double(EEG.srate)); %#ok<SAGROW>
    end
end
fprintf('Loaded %d trials from %d subjects.\n', numel(Trials), numel(unique({Trials.subject})));

%% Extract MI vs VMI trials in 0-0.8s window
tidx = 1; % placeholder; set per trial below
keep_idx = [];
for i=1:numel(Trials)
    if ~strcmp(Trials(i).mode,'MI') && ~strcmp(Trials(i).mode,'VMI'), continue; end
    t = Trials(i).times;
    idx = t >= t_start*1000 & t <= t_end*1000;
    if sum(idx) < 10, continue; end
    X = Trials(i).data(:, idx);
    keep_idx = [keep_idx i]; %#ok<AGROW>
end
fprintf('MI+VMI trials in 0-0.8s: %d\n', numel(keep_idx));

% Build feature matrix: log-var per channel (data already 8-30 Hz)
X_all = zeros(numel(keep_idx), size(Trials(1).data,1));
y_all = cell(numel(keep_idx), 1);  % pre-allocate as cell array
sub_all = cell(numel(keep_idx), 1);
n_ch = size(Trials(1).data, 1);

for ii=1:numel(keep_idx)
    i = keep_idx(ii);
    t = Trials(i).times;
    idx = t >= t_start*1000 & t <= t_end*1000;
    if sum(idx) < 10, continue; end
    X = Trials(i).data(:, idx);
    X_all(ii,:) = log(var(X, [], 2) + 1e-10);
    y_all{ii} = Trials(i).mode;
    sub_all{ii} = Trials(i).subject;
end

[uniq_sub, ~, sub_idx] = unique(sub_all);
n_sub = numel(uniq_sub);

%% LOSO permutation
fprintf('\nRunning %d label shuffles under LOSO...\n', n_shuffles);
rng(42, 'twister');
null_bacc = zeros(n_shuffles, 1);

for ps=1:n_shuffles
    if mod(ps,20)==0, fprintf('  shuffle %d/%d\n', ps, n_shuffles); end
    
    % Shuffle MI/VMI labels within each subject
    y_shuff = y_all;
    for si=1:n_sub
        is_s = strcmp(sub_all, uniq_sub(si));
        y_s = y_shuff(is_s);
        y_shuff(is_s) = y_s(randperm(numel(y_s)));
    end
    
    fold_bacc = zeros(n_sub, 1);
    for fi=1:n_sub
        test_s = strcmp(sub_all, uniq_sub(fi));
        train_s = ~test_s;
        
        X_tr = X_all(train_s,:);
        y_shuff_tr = y_shuff(train_s);
        if ~iscell(y_shuff_tr), y_shuff_tr = cellstr(y_shuff_tr); end
        X_te = X_all(test_s,:);
        y_te = y_all(test_s);
        if ~iscell(y_te), y_te = cellstr(y_te); end
        y_tr = y_shuff_tr;  % shuffled labels for training

        W = csp_train(X_tr, y_tr, m_eff);
        if any(strcmp(class(y_tr), 'double'))
            error('y_tr still double at csp_train call! train_s sum=%d', sum(train_s));
        end
        Xc_tr = X_tr - mean(X_tr, 1);
        Xc_te = X_te - mean(X_te, 1);
        Z_tr = Xc_tr * W; Z_te = Xc_te * W;
        f_tr = log(var(Z_tr, [], 1) + 1e-10);
        f_te = log(var(Z_te, [], 1) + 1e-10);
        
        [~,~,yu] = unique(y_tr);
        c1 = mean(f_tr(yu==yu(1),:), 1);
        c2 = mean(f_tr(yu==yu(2),:), 1);
        d1 = sum((f_te - c1).^2, 2);
        d2 = sum((f_te - c2).^2, 2);
        % Assign to nearest centroid: d1<d2 -> class 1, else class 2
        [~,pred_idx] = min([d1 d2], [], 2);
        y_pred = y_tr(pred_idx);
        
        fold_bacc(fi) = mean(strcmp(y_pred, y_te));
    end
    null_bacc(ps) = mean(fold_bacc);
end

%% Results
p_val = mean(null_bacc >= observed_bacc);
z_score = (observed_bacc - mean(null_bacc)) / std(null_bacc);
fprintf('\n=== Permutation Test ===\n');
fprintf('Observed bACC:  %.4f\n', observed_bacc);
fprintf('Null mean:      %.4f\n', mean(null_bacc));
fprintf('Null std:       %.4f\n', std(null_bacc));
fprintf('Null range:     [%.4f, %.4f]\n', min(null_bacc), max(null_bacc));
fprintf('p-value:        %.4f\n', p_val);
fprintf('z-score:        %.2f\n', z_score);

%% Plot
fig = figure('Position',[100,100,520,320],'Color','white');
histogram(null_bacc, 35, 'EdgeColor','[0.3 0.3 0.4]','FaceColor',[0.45 0.52 0.65],'Normalization','probability');
hold on;
plot([observed_bacc observed_bacc], ylim, 'r-', 'LineWidth',3.5);
fill([observed_bacc observed_bacc observed_bacc+0.01], [0 ylim ylim(2) 0], ...
    'r', 'FaceAlpha',0.12,'EdgeColor','none');
xlabel('bACC'); ylabel('Probability');
title(sprintf('MI_vs_VMI Permutation Test (n=%d shuffles)\\nObserved=%.3f, Null\\mu=%.3f, p=%.4f, z=%.2f', ...
    n_shuffles, observed_bacc, mean(null_bacc), p_val, z_score),'FontSize',10);
legend({'Null distribution', sprintf('Observed (%.3f)', observed_bacc)},'Location','best');
grid on; set(gca,'FontSize',9);
saveas(fig, fullfile(out_dir, 'permutation_null_dist.png')); close(fig);

csvwrite(fullfile(out_dir, 'null_bacc_distribution.csv'), null_bacc);
dlmwrite(fullfile(out_dir, 'permutation_summary.csv'), ...
    [observed_bacc, mean(null_bacc), std(null_bacc), p_val, z_score, n_shuffles], ...
    'delimiter',',', 'precision',6);
fprintf('\nSaved: %s\n', out_dir);

%% ========== Helper functions ==========
function EEG = load_single_set(set_path)
    S = load(set_path, '-mat');
    if isfield(S,'EEG'), EEG = S.EEG; else, EEG = S; end
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(fileparts(set_path), char(EEG.data));
        fid = fopen(fdt_path, 'rb', 'ieee-le');
        raw = fread(fid, [EEG.nbchan EEG.pnts * EEG.trials], 'float32=>double');
        fclose(fid);
        EEG.data = reshape(raw, [EEG.nbchan, EEG.pnts, EEG.trials]);
    end
end

function code = epoch_task_code(EEG, tr)
    code = NaN;
    if isfield(EEG,'epoch') && numel(EEG.epoch)>=tr && isfield(EEG.epoch(tr),'eventtype')
        et = EEG.epoch(tr).eventtype;
        if iscell(et), vals = et; else, vals = {et}; end
        for i=1:numel(vals)
            s = char(string(vals{i}));
            tok = regexp(s,'T(\d\d)_task','tokens','once');
            if ~isempty(tok), code = str2double(tok{1}); return; end
        end
    end
end

function [hand,mode,action] = condition_factors(code)
    if code <= 6, hand = 'L'; else, hand = 'R'; end
    pair = mod(code-1,6)+1;
    if pair <= 2, mode='MI'; elseif pair <= 4, mode='VMI'; else, mode='REAL'; end
    if mod(code,2)==1, action='Open'; else, action='Close'; end
end

function W = csp_train(X, y, m)
    % Ensure y is a cell array of strings
    if ischar(y)
        y = cellstr(y);
    elseif ~iscell(y)
        y = cellstr(y);
    end
    [~,~,yu] = unique(y);
    C1 = 0; C2 = 0; n1=0; n2=0;
    for i=1:size(X,1)
        if strcmp(y{i}, yu{1}), C1=C1+X(i,:)'*X(i,:); n1=n1+1;
        else, C2=C2+X(i,:)'*X(i,:); n2=n2+1; end
    end
    C1 = C1/max(n1,1); C2 = C2/max(n2,1);
    R = C1 + C2 + eye(size(C1))*1e-10;
    [V,D] = eig(C1, R); [~,ord] = sort(diag(D),'descend'); V=V(:,ord);
    m = min(m, floor(size(V,2)/2));
    W = [V(:,1:m) V(:,end-m+1:end)]';
end
