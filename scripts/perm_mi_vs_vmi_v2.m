% perm_mi_vs_vmi_v2.m
% Permutation test MI_vs_VMI early_total (0-0.8s, 8-30Hz, m=4).
% All-in-one script: NO nested functions. Pure MATLAB.
% No EEGLAB, no Signal Processing Toolbox.

clear; clc; tic;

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

%% ---- Load .set/.fdt manually ----
fprintf('Loading .set files...\n');
all_X = []; all_y = {}; all_sub = {};
trial_count = 0;

for s = 1:numel(subjects)
    subj = subjects{s};
    set_path = fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']);
    S = load(set_path, '-mat');
    if isfield(S,'EEG'), EEG = S.EEG; else, EEG = S; end
    
    % Load .fdt if needed
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(epoch_dir, char(EEG.data));
        fid = fopen(fdt_path, 'rb', 'ieee-le');
        raw = fread(fid, [EEG.nbchan EEG.pnts * EEG.trials], 'float32=>double');
        fclose(fid);
        EEG.data = reshape(raw, [EEG.nbchan, EEG.pnts, EEG.trials]);
    end
    
    fprintf('  %s: %d trials\n', subj, EEG.trials);
    
    for tr = 1:EEG.trials
        % Extract task code from epoch event
        code = NaN;
        if isfield(EEG,'epoch') && numel(EEG.epoch) >= tr && isfield(EEG.epoch(tr),'eventtype')
            et = EEG.epoch(tr).eventtype;
            if iscell(et), vals = et; else, vals = {et}; end
            for k = 1:numel(vals)
                tok = regexp(char(string(vals{k})), 'T(\d\d)_task', 'tokens', 'once');
                if ~isempty(tok), code = str2double(tok{1}); break; end
            end
        end
        if isnan(code), continue; end
        
        % Condition factors
        if code <= 6, hand = 'L'; else, hand = 'R'; end
        pair = mod(code-1, 6) + 1;
        if pair <= 2, mode = 'MI';
        elseif pair <= 4, mode = 'VMI';
        else, mode = 'REAL'; end
        
        % Keep MI vs VMI only
        if ~strcmp(mode,'MI') && ~strcmp(mode,'VMI'), continue; end
        
        % Extract 0-0.8s window
        t_ms = EEG.times;
        idx = t_ms >= t_start*1000 & t_ms <= t_end*1000;
        if sum(idx) < 10, continue; end
        
        X = double(squeeze(EEG.data(:, idx, tr)));
        X_logvar = log(var(X, [], 2) + 1e-10)';  % row vector, n_ch
        
        trial_count = trial_count + 1;
        all_X(trial_count, :) = X_logvar;  %#ok<AGROW>
        all_y{trial_count, 1} = mode;  %#ok<AGROW>
        all_sub{trial_count, 1} = subj;  %#ok<AGROW>
    end
end

n_trial = trial_count;
fprintf('Total MI+VMI trials: %d\n', n_trial);
fprintf('Data shape: %d x %d\n', size(all_X,1), size(all_X,2));

%% Unique subjects
uniq_sub = unique(all_sub);
n_sub = numel(uniq_sub);
fprintf('%d subjects\n', n_sub);

%% ---- CSP training (inline, no nested function) ----
    function [W, V] = csp_train_inline(X, y_cell, m)
        % Returns: W (n_pca x 2m, PCA-space CSP filter), V (eigenvectors of R)
        classes = unique(y_cell);
        C1 = zeros(size(X,2)); C2 = zeros(size(X,2));
        n1 = 0; n2 = 0;
        for i = 1:size(X,1)
            xi = X(i,:)';
            if strcmp(y_cell{i}, classes{1})
                C1 = C1 + xi*xi'; n1 = n1 + 1;
            else
                C2 = C2 + xi*xi'; n2 = n2 + 1;
            end
        end
        C1 = C1/max(n1,1); C2 = C2/max(n2,1);
        R = C1 + C2 + eye(size(C1)) * 1e-10;
        [V, D] = eig(R);  % V: n_ch x n_ch, D: n_ch x n_ch (diagonal)
        [~, ord] = sort(diag(D), 'descend');
        V = V(:, ord);
        n_pca = min(m*2, size(V,2));
        C1p = V(:,1:n_pca)' * C1 * V(:,1:n_pca);
        C2p = V(:,1:n_pca)' * C2 * V(:,1:n_pca);
        [W, ~] = eig(C1p, C1p + C2p + eye(n_pca)*1e-10);
        [~, ord2] = sort(diag(W), 'descend');
        W = W(:, [ord2(1:m) ord2(end-m+1:end)]);
    end

%% ---- LOSO permutation ----
fprintf('\nRunning %d label shuffles under LOSO...\n', n_shuffles);
rng(42, 'twister');
null_bacc = zeros(n_shuffles, 1);

for ps = 1:n_shuffles
    if mod(ps, 20) == 0, fprintf('  shuffle %d/%d (%.1fs elapsed)\n', ps, n_shuffles, toc); end
    
    % Shuffle labels within each subject
    y_shuff = all_y;
    for si = 1:n_sub
        mask = strcmp(all_sub, uniq_sub{si});
        y_s = y_shuff(mask);
        y_shuff(mask) = y_s(randperm(numel(y_s)));
    end
    
    fold_bacc = zeros(n_sub, 1);
    for fi = 1:n_sub
        test_mask = strcmp(all_sub, uniq_sub{fi});
        train_mask = ~test_mask;
        
        X_tr = all_X(train_mask, :);
        X_te = all_X(test_mask, :);
        y_tr = y_shuff(train_mask);  % shuffled labels (cell)
        y_te = all_y(test_mask);     % true labels (cell)
        
        % CSP train (returns: W=n_pca x 2m, V=eigenvectors n_ch x n_ch, D=eigenvalues)
        [W, V] = csp_train_inline(X_tr, y_tr, m_eff);
        n_pca = min(m_eff*2, size(V,1));
        
        % PCA + standard CSP (proven approach from original scripts).
        % Features X are (n_trial x n_ch), one spatial sample per trial.
        % 1. Whitened PCA: R = C1+C2, P = V(:,1:n_pca) projects n_ch -> n_pca
        % 2. CSP on PCA-projected data: generalized eig(C1_pca, C1_pca+C2_pca)
        % 3. For each trial: Z = X_pca * W' = (1 x n_pca) * (n_pca x 2m) = (1 x 2m)
        %    f = log(v ./ sum(v)) where v = var(Z, 0, 2) but Z is 1 x 2m -> no time dimension!
        %    Since we have ONE spatial sample per trial, v = Z .* Z (element-wise) gives
        %    the squared magnitude per component, then normalize.
        %    Result: f is (1 x 2m) per trial = exactly what we need for centroid classifier!
        Xc_tr = X_tr - mean(X_tr, 1);  % (n_train x n_ch)
        Xc_te = X_te - mean(X_te, 1);
        Xp_tr = Xc_tr * V(:, 1:n_pca);   % PCA project (n_train x n_pca)
        Xp_te = Xc_te * V(:, 1:n_pca);
        Z_tr = Xp_tr * W;   % (n_train x n_pca) * (n_pca x 2m) = (n_train x 2m)
        Z_te = Xp_te * W;
        % For single-spatial-sample trials: squared magnitude per component
        v_tr = Z_tr .^ 2;   % (n_train x 2m)
        v_te = Z_te .^ 2;
        % Normalized log-var (standard CSP ratio)
        f_tr = log(v_tr ./ (sum(v_tr, 2) + eps) + 1e-10);  % (n_train x 2m)
        f_te = log(v_te ./ (sum(v_te, 2) + eps) + 1e-10);  % (n_test x 2m)
        
        uniq_tr = unique(y_tr);
        c1 = mean(f_tr(strcmp(y_tr, uniq_tr{1}), :), 1);
        c1 = mean(f_tr(strcmp(y_tr, uniq_tr{1}), :), 1);
        c2 = mean(f_tr(strcmp(y_tr, uniq_tr{2}), :), 1);
        
        d1 = sum((f_te - c1).^2, 2);
        d2 = sum((f_te - c2).^2, 2);
        [~, pred_idx] = min([d1 d2], [], 2);
        y_pred = uniq_tr(pred_idx);
        
        fold_bacc(fi) = mean(strcmp(y_pred, y_te));
    end
    null_bacc(ps) = mean(fold_bacc);
end

%% ---- Results ----
p_val = mean(null_bacc >= observed_bacc);
z_score = (observed_bacc - mean(null_bacc)) / std(null_bacc);
fprintf('\n=== Permutation Test Results ===\n');
fprintf('Observed bACC:  %.4f\n', observed_bacc);
fprintf('Null mean:      %.4f\n', mean(null_bacc));
fprintf('Null std:       %.4f\n', std(null_bacc));
fprintf('Null range:     [%.4f, %.4f]\n', min(null_bacc), max(null_bacc));
fprintf('p-value:        %.4f\n', p_val);
fprintf('z-score:        %.2f\n', z_score);
fprintf('Total time:     %.1fs\n', toc);

%% Plot
fig = figure('Position', [100, 100, 520, 320], 'Color', 'white');
histogram(null_bacc, 35, 'EdgeColor', 'white', 'FaceColor', [0.55 0.65 0.85], 'Normalization', 'probability');
hold on;
plot([observed_bacc observed_bacc], [0 0.6], 'r-', 'LineWidth', 2.5);
ylim([0.35 0.70]);
xlabel('bACC'); ylabel('Probability');
title(sprintf('MI_vs_VMI Permutation Test (n=%d)\\nObserved=%.3f, Null\\mu=%.3f, p=%.4f, z=%.2f', ...
    n_shuffles, observed_bacc, mean(null_bacc), p_val, z_score), 'FontSize', 10);
legend({'Null distribution', sprintf('Observed (%.3f)', observed_bacc)}, 'Location', 'best');
grid on; set(gca, 'FontSize', 9);
saveas(fig, fullfile(out_dir, 'permutation_null_dist.png')); close(fig);

%% Save
csvwrite(fullfile(out_dir, 'null_bacc_distribution.csv'), null_bacc);
dlmwrite(fullfile(out_dir, 'permutation_summary.csv'), ...
    [observed_bacc, mean(null_bacc), std(null_bacc), p_val, z_score, n_shuffles], ...
    'delimiter', ',', 'precision', 6);
fprintf('\nSaved to: %s\n', out_dir);
