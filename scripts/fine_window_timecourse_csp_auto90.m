% fine_window_timecourse_csp_auto90.m
% Fine-grained sliding-window CSP analysis for MI_vs_VMI and VMI_vs_REAL.
% Windows: 0.8s duration, step 0.1s, from 0.0s to 3.5s.
% Band: 8-30 Hz (total), also separate mu (8-13) and beta (13-30).
% Pure MATLAB.

addpath('/Users/yuwan/code/eeg/scripts');

%% Settings
m_eff = 4;  % best from focused analysis
fs = 500;
win_dur = 0.8;   % seconds
win_step = 0.1;  % seconds
t_max = 3.5;     % max window start

% Bands
bands = struct('name',{'total','mu','beta'}, 'lo',{8,8,13}, 'hi',{30,13,30});

% Tasks to analyze
tasks = {'MI_vs_VMI', 'VMI_vs_REAL'};

fprintf('=== Fine-Grained Time-Window CSP Analysis ===\n');
fprintf('Duration: %.1fs, Step: %.1fs, m=%d\n', win_dur, win_step, m_eff);

%% Load data
fprintf('\nLoading data...\n');
[data, labels, ch_labels, sub_ids] = fast_load_epoched_set('/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched', 'auto90');
n_trials = size(data, 1); n_ch = size(data, 2); n_samp = size(data, 3);
fprintf('Loaded %d trials, %d ch, %d samples\n', n_trials, n_ch, n_samp);

[uniq_sub, ~, idx_sub] = unique(sub_ids);
n_sub = numel(uniq_sub);

% Pre-filter per trial
[b_bp, a_bp] = butter(4, [8/(fs/2) 30/(fs/2)], 'bandpass');
X_bp_all = zeros(size(data));
for t=1:n_trials
    for c=1:n_ch
        X_bp_all(t,c,:) = filtfilt(b_bp, a_bp, squeeze(data(t,c,:)));
    end
end

% Generate windows
win_starts = 0:win_step:t_max;
win_ends = win_starts + win_dur;
n_win = numel(win_starts);
fprintf('%d windows: %.1f-%.1fs to %.1f-%.1fs\n', ...
    n_win, win_starts(1), win_ends(1), win_starts(end), win_ends(end));

% Results storage
results = cell(n_win, numel(bands), numel(tasks));

%% Per-window, per-band, per-task analysis
for wi = 1:n_win
    t_start = win_starts(wi); t_end = win_ends(wi);
    s_samp = round(t_start * fs) + 1;
    e_samp = round(t_end * fs);
    
    % Extract window
    Xw = X_bp_all(:, :, s_samp:e_samp);
    
    % Per-trial log-var features (all channels, full band)
    feat_full = zeros(n_trials, n_ch);
    for t=1:n_trials
        feat_full(t,:) = log(var(squeeze(Xw(t,:,:)), [], 2) + 1e-10);
    end
    
    % Band-specific features (for mu and beta)
    [b_mu, a_mu] = butter(4, [8/(fs/2) 13/(fs/2)], 'bandpass');
    [b_beta, a_beta] = butter(4, [13/(fs/2) 30/(fs/2)], 'bandpass');
    feat_mu = zeros(n_trials, n_ch);
    feat_beta = zeros(n_trials, n_ch);
    for t=1:n_trials
        x_t = squeeze(data(t,:,:));
        x_mu = filtfilt(b_mu, a_mu, x_t, [], 2);
        x_beta = filtfilt(b_beta, a_beta, x_t, [], 2);
        feat_mu(t,:) = log(var(x_mu(:, s_samp:e_samp), [], 2) + 1e-10);
        feat_beta(t,:) = log(var(x_beta(:, s_samp:e_samp), [], 2) + 1e-10);
    end
    
    feats = {feat_full, feat_mu, feat_beta};
    
    for bi = 1:numel(bands)
        feat = feats{bi};
        
        for ti = 1:numel(tasks)
            task = tasks{ti};
            if strcmp(task, 'MI_vs_VMI')
                t_filter = ismember(labels, {'MI','VMI'});
            else
                t_filter = ismember(labels, {'VMI','REAL'});
            end
            X_task = feat(t_filter,:);
            y_task = labels(t_filter);
            sub_task = sub_ids(t_filter);
            
            % LOSO
            fold_bacc = zeros(n_sub, 1);
            for fi = 1:n_sub
                test_s = (sub_task == uniq_sub(fi));
                train_s = ~test_s;
                
                X_tr = X_task(train_s,:); y_tr = y_task(train_s);
                X_te = X_task(test_s,:);  y_te = y_task(test_s);
                
                [W, ~] = csp_train(X_tr, y_tr, m_eff, m_eff*2);
                
                Xc_tr = X_tr - mean(X_tr, 1);
                Xc_te = X_te - mean(X_te, 1);
                Z_tr = Xc_tr * W; Z_te = Xc_te * W;
                f_tr = log(var(Z_tr, [], 1) + 1e-10);
                f_te = log(var(Z_te, [], 1) + 1e-10);
                
                [~,~,yu] = unique(y_tr);
                c1 = mean(f_tr(yu==yu(1),:),1);
                c2 = mean(f_tr(yu==yu(2),:),1);
                d1 = sum((f_te - c1).^2, 2);
                d2 = sum((f_te - c2).^2, 2);
                y_pred = y_tr(sign(d2-d1)+1==1);
                fold_bacc(fi) = mean(y_pred == y_te);
            end
            bacc = mean(fold_bacc);
            
            mid_t = t_start + win_dur/2;
            results{wi, bi, ti} = struct('t_start',t_start,'t_end',t_end,'mid_t',mid_t,...
                'band',bands(bi).name,'task',task,'bacc',bacc,'fold_bacc',fold_bacc);
            
            if mod(wi,5)==1 && bi==1
                fprintf('  Window %.1f-%.1fs (%s, %s): bACC=%.4f\n', ...
                    t_start, t_end, task, bands(bi).name, bacc);
            end
        end
    end
    if mod(wi, 10)==0, fprintf('  [%d/%d windows done]\n', wi, n_win); end
end

%% Plot: timecourse heatmaps per task per band
out_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90/fine_window';
if ~exist(out_dir,'dir'), mkdir(out_dir); end

for ti = 1:numel(tasks)
    task = tasks{ti};
    for bi = 1:numel(bands)
        band = bands(bi).name;
        
        % Extract bACC for this task/band across all windows
        acc_vec = zeros(n_win, 1);
        mid_ts = zeros(n_win, 1);
        for wi=1:n_win
            acc_vec(wi) = results{wi,bi,ti}.bacc;
            mid_ts(wi) = results{wi,bi,ti}.mid_t;
        end
        
        % Also get per-fold for significance
        fold_acc = zeros(n_win, n_sub);
        for wi=1:n_win
            fold_acc(wi,:) = results{wi,bi,ti}.fold_bacc;
        end
        
        % Save CSV
        T = table(mid_ts', win_starts', win_ends', acc_vec', ...
            'VariableNames',{'mid_time','t_start','t_end','bacc'});
        fname = fullfile(out_dir, sprintf('timecourse_%s_%s.csv', task, band));
        writetable(T, fname);
        
        % Plot
        fig = figure('Position',[100,100,560,280],'Color','white');
        subplot(2,1,1);
        plot(mid_ts, acc_vec, 'b-o', 'MarkerSize',4, 'LineWidth',1.5);
        hold on;
        yline(0.5, 'k--', 'Label','chance','LabelHorizontalAlignment','left');
        yline(0.63, 'r--', 'Label','observed','LabelHorizontalAlignment','left');
        % Mark significant windows (mean fold acc > individual chance)
        sig_w = acc_vec > (mean(fold_acc,2) + std(fold_acc,[],2));
        if any(sig_w)
            scatter(mid_ts(sig_w), acc_vec(sig_w), 60, 'r^','filled');
        end
        xlabel('Window center (s)'); ylabel('bACC');
        title(sprintf('%s · %s (m=%d, %.1fs win)', task, band, m_eff, win_dur));
        ylim([0.42 0.70]); grid on;
        legend({'bACC','chance','observed (0-0.8s)'}, 'Location','best');
        
        subplot(2,1,2);
        imagesc(mid_ts, 1:n_sub, fold_acc');
        colormap parula; caxis([0.3 0.9]);
        xlabel('Window center (s)'); ylabel('Subject');
        title('Per-subject accuracy');
        colorbar;
        set(gca,'YDir','normal','FontSize',8);
        
        sgtitle(sprintf('%s · %s · %s', task, band, datestr(now,'yyyymmdd')), 'FontSize',10);
        saveas(fig, fullfile(out_dir, sprintf('timecourse_%s_%s.png', task, band)));
        close(fig);
    end
end

% Summary: find best window per task per band
fprintf('\n=== Best Windows ===\n');
summary_rows = {};
for ti=1:numel(tasks)
    task = tasks{ti};
    for bi=1:numel(bands)
        band = bands(bi).name;
        accs = zeros(n_win,1);
        for wi=1:n_win, accs(wi) = results{wi,bi,ti}.bacc; end
        [best_acc, best_wi] = max(accs);
        bt = results{best_wi,bi,ti};
        fprintf('%s %s: best %.1f-%.1fs bACC=%.4f\n', task, band, bt.t_start, bt.t_end, best_acc);
        summary_rows{end+1,1} = task; %#ok<AGROW>
        summary_rows{end,2} = band;
        summary_rows{end,3} = bt.t_start;
        summary_rows{end,4} = bt.t_end;
        summary_rows{end,5} = best_acc;
        summary_rows{end,6} = mean(accs);
        summary_rows{end,7} = std(accs);
    end
end
Tsum = cell2table(summary_rows, 'VariableNames',{'task','band','t_start','t_end','best_bacc','mean_bacc','std_bacc'});
writetable(Tsum, fullfile(out_dir, 'best_windows_summary.csv'));
fprintf('\nSaved to: %s\n', out_dir);

% --- Helper ---
function [W, D] = csp_train(X, y, m, n_pca)
    [~,~,y_u] = unique(y);
    C1 = cov(X(y==y_u(1),:));
    C2 = cov(X(y==y_u(2),:));
    [V, D] = eig(C1 + C2);
    d = diag(D); [~,si] = sort(d,'descend');
    V = V(:,si);
    P = V(:,1:n_pca);
    X_pca = X * P;
    C1p = cov(X_pca(y==y_u(1),:));
    C2p = cov(X_pca(y==y_u(2),:));
    [W,~] = eig(C1p, C1p + C2p);
    [~,si] = sort(diag(W),'descend');
    W = W(:, [si(1:m) si(end-m+1:end)]);
end
