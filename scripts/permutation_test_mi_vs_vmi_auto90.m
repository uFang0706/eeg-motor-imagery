% permutation_test_mi_vs_vmi_auto90.m
% Permutation test for MI_vs_VMI early_total (bACC=0.63).
% Shuffles trial labels within each LOSO fold to build null distribution.
% Pure MATLAB: no EEGLAB.

addpath('/Users/yuwan/code/eeg/scripts');

%% Config
n_shuffles = 200;
observed_bacc = 0.632;  % from focused_best_window_csp

% MI_vs_VMI, early_total: 0.0-0.8s, 8-30 Hz, m=4, centroid classifier
m_eff = 4;
fs = 500;
t_start = 0.0; t_end = 0.8;

% Data already bandpassed 8-30 Hz during epoching - use directly.
% Just window to 0-0.8s.

% PCA components to retain (keep m_eff*2)
n_pca = m_eff * 2;

%% Load data
fprintf('Loading data...\n');
[data, labels, ch_labels, sub_ids] = fast_load_epoched_set('/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched', 'auto90');
n_trials = size(data, 1); n_ch = size(data, 2); n_samp = size(data, 3);
fprintf('Loaded %d trials, %d ch, %d samples\n', n_trials, n_ch, n_samp);

% Extract time window
win_s = round(t_start * fs) + 1;
win_e = round(t_end * fs);
X = data(:, win_s:win_e, :);  % (n_trials x n_ch x n_win_samp)
[n_trials, n_ch, n_win] = size(X);
fprintf('Window: %d samples (%.2f-%.2fs)\n', n_win, t_start, t_end);

% Get unique subjects
[uniq_sub, ~, idx_sub] = unique(sub_ids);
n_sub = numel(uniq_sub);
fprintf('%d subjects\n', n_sub);

% Filter MI vs VMI trials only
task_names = {'MI','VMI'};
is_mivmi = ismember(labels, task_names);
X_mivmi = X(is_mivmi,:,:);
y_mivmi = labels(is_mivmi);
sub_mivmi = sub_ids(is_mivmi);
n_trial = size(X_mivmi, 1);
fprintf('MI+VMI trials: %d\n', n_trial);

% Log-variance features per trial (data already 8-30 Hz bandpassed)
feat_all = zeros(n_trial, n_ch);
for t=1:n_trial
    feat_all(t,:) = log(var(squeeze(X_mivmi(t,:,:)), [], 2) + 1e-10);
end
feat_mivmi = feat_all;

%% LOSO permutation
fprintf('\nRunning %d permutations under LOSO...\n', n_shuffles);
rng(42, 'twister');
null_bacc = zeros(n_shuffles, 1);

for ps = 1:n_shuffles
    if mod(ps, 20) == 0, fprintf('  shuffle %d/%d\n', ps, n_shuffles); end
    
    % Shuffle labels within each subject
    y_shuff = y_mivmi;
    for si = 1:n_sub
        is_s = (sub_mivmi == uniq_sub(si));
        y_s = y_shuff(is_s);
        y_shuff(is_s) = y_s(randperm(length(y_s)));
    end
    
    % LOSO with shuffled labels
    fold_bacc = zeros(n_sub, 1);
    for fi = 1:n_sub
        test_s = (sub_mivmi == uniq_sub(fi));
        train_s = ~test_s;
        
        X_train = feat_mivmi(train_s,:);
        y_train = y_shuff(train_s);
        X_test = feat_mivmi(test_s,:);
        y_test = y_shuff(test_s);
        
        [W, ~] = csp_train(X_train, y_train, m_eff, n_pca);
        
        % Project
        Xc_train = X_train - mean(X_train, 1);
        Xc_test = X_test - mean(X_test, 1);
        Z_train = Xc_train * W;
        Z_test = Xc_test * W;
        
        % Log-var features
        f_train = log(var(Z_train, [], 1) + 1e-10);
        f_test = log(var(Z_test, [], 1) + 1e-10);
        
        % Centroid classifier
        [~,~,y_u] = unique(y_train);
        c1 = mean(f_train(y_u==y_u(1),:), 1);
        c2 = mean(f_train(y_u==y_u(2),:), 1);
        d1 = sum((f_test - c1).^2, 2);
        d2 = sum((f_test - c2).^2, 2);
        y_pred = y_train(sign(d2-d1)+1 == 1);
        
        fold_bacc(fi) = mean(y_pred == y_test);
    end
    null_bacc(ps) = mean(fold_bacc);
end

%% Compute p-value and plot
p_val = mean(null_bacc >= observed_bacc);
fprintf('\n=== Permutation Test Results ===\n');
fprintf('Observed bACC: %.4f\n', observed_bacc);
fprintf('Null mean:     %.4f\n', mean(null_bacc));
fprintf('Null std:      %.4f\n', std(null_bacc));
fprintf('Null range:    [%.4f, %.4f]\n', min(null_bacc), max(null_bacc));
fprintf('p-value:       %.4f\n', p_val);
fprintf('z-score:       %.2f\n', (observed_bacc - mean(null_bacc)) / std(null_bacc));

% Plot
fig = figure('Position', [100, 100, 500, 350], 'Color','white');
histogram(null_bacc, 30, 'EdgeColor','white', 'FaceColor',[0.6 0.6 0.8], 'Normalization','probability');
hold on;
plot([observed_bacc observed_bacc], ylim, 'r-', 'LineWidth', 2.5);
y = ylim; fill([observed_bacc observed_bacc observed_bacc+0.01], [0 y(2) y(2) 0], 'r', 'FaceAlpha', 0.15);
xlabel('bACC'); ylabel('Probability');
title(sprintf('MI_vs_VMI Permutation Test (n=%d)\nObserved=%.3f, Null mean=%.3f, p=%.4f', ...
    n_shuffles, observed_bacc, mean(null_bacc), p_val), 'FontSize', 10);
legend({'Null distribution', sprintf('Observed (%.3f)', observed_bacc)}, 'Location','best');
grid on; set(gca, 'FontSize', 9);

out_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90/permutation';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
saveas(fig, fullfile(out_dir, 'permutation_null_dist.png'));
close(fig);
fprintf('\nSaved: %s\n', fullfile(out_dir, 'permutation_null_dist.png'));

% Save CSV
csvwrite(fullfile(out_dir, 'null_bacc_distribution.csv'), null_bacc);
dlmwrite(fullfile(out_dir, 'permutation_summary.csv'), ...
    [observed_bacc, mean(null_bacc), std(null_bacc), p_val], ...
    'delimiter',',', 'precision',6);
fclose all;

function [W, D] = csp_train(X, y, m, n_pca)
    [~,~,y_u] = unique(y);
    C1 = cov(X(y==y_u(1),:));
    C2 = cov(X(y==y_u(2),:));
    [V, D] = eig(C1 + C2);
    d = diag(D); [~,si] = sort(d, 'descend');
    V = V(:,si);
    P = V(:,1:n_pca);
    X_pca = X * P;
    C1_pca = cov(X_pca(y==y_u(1),:));
    C2_pca = cov(X_pca(y==y_u(2),:));
    [W, ~] = eig(C1_pca, C1_pca + C2_pca);
    [~,si] = sort(diag(W), 'descend');
    W = W(:, [si(1:m) si(end-m+1:end)]);
end
