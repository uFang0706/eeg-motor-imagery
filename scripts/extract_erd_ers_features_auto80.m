% Extract baseline-normalized ERD/ERS features from epoched 8-30 Hz datasets - Auto80 sensitivity.
% Uses already epoched data [-1,4]s. Computes bandpower in baseline [-1,0)s
% and task [0,4]s windows for C3/C4/Cz, then log ratio and percent change.
clear; clc;
project_dir = '/Users/yuwan/code/eeg';
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
log_dir = fullfile(out_root, 'logs');
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
channels_of_interest = {'C3','C4','Cz'};
condition_names = {'L_MI_Open','L_MI_Close','L_VMI_Open','L_VMI_Close','L_REAL_Open','L_REAL_Close', ...
                   'R_MI_Open','R_MI_Close','R_VMI_Open','R_VMI_Close','R_REAL_Open','R_REAL_Close'};
addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>
trial_path = fullfile(log_dir, 'erd_ers_auto80_trial_features.csv');
mean_path = fullfile(log_dir, 'erd_ers_auto80_condition_channel_means.csv');
fid = fopen(trial_path, 'w');
fprintf(fid, 'subject,trial,condition_code,condition,hand,mode,action,channel,mu_base,mu_task,mu_log_ratio,mu_percent_change,beta_base,beta_task,beta_log_ratio,beta_percent_change,total_base,total_task,total_log_ratio,total_percent_change\n');
for s = 1:numel(subjects)
    subj = subjects{s};
    fprintf('ERD/ERS extraction %s\n', subj);
    EEG = pop_loadset('filename', [subj '_epoched_8-30_auto80.set'], 'filepath', epoch_dir);
    EEG = eeg_checkset(EEG);
    labels = {EEG.chanlocs.labels};
    base_idx = find(EEG.times >= -1000 & EEG.times < 0);
    task_idx = find(EEG.times >= 0 & EEG.times < 4000);
    if isempty(base_idx) || isempty(task_idx)
        error('Missing baseline or task samples for %s', subj);
    end
    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code) || code < 1 || code > 12
            code_str = 'NA'; cond = 'UNKNOWN'; hand=''; mode=''; action='';
        else
            code_str = sprintf('T%02d', code); cond = condition_names{code};
            [hand, mode, action] = condition_factors(code);
        end
        for c = 1:numel(channels_of_interest)
            idx = find(strcmpi(labels, channels_of_interest{c}), 1);
            if isempty(idx), continue; end
            xb = double(squeeze(EEG.data(idx, base_idx, tr)));
            xt = double(squeeze(EEG.data(idx, task_idx, tr)));
            [mu_b, beta_b, total_b] = fft_bandpowers(xb, EEG.srate);
            [mu_t, beta_t, total_t] = fft_bandpowers(xt, EEG.srate);
            mu_lr = log((mu_t + eps) / (mu_b + eps));
            beta_lr = log((beta_t + eps) / (beta_b + eps));
            total_lr = log((total_t + eps) / (total_b + eps));
            mu_pc = 100 * (mu_t - mu_b) / (mu_b + eps);
            beta_pc = 100 * (beta_t - beta_b) / (beta_b + eps);
            total_pc = 100 * (total_t - total_b) / (total_b + eps);
            fprintf(fid, '"%s",%d,"%s","%s","%s","%s","%s","%s",%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n', ...
                subj,tr,code_str,cond,hand,mode,action,labels{idx},mu_b,mu_t,mu_lr,mu_pc,beta_b,beta_t,beta_lr,beta_pc,total_b,total_t,total_lr,total_pc);
        end
    end
end
fclose(fid);

T = readtable(trial_path, 'TextType', 'string');
[G, subjG, codeG, condG, handG, modeG, actionG, chanG] = findgroups(T.subject, T.condition_code, T.condition, T.hand, T.mode, T.action, T.channel);
vars = {'mu_log_ratio','mu_percent_change','beta_log_ratio','beta_percent_change','total_log_ratio','total_percent_change'};
outT = table(subjG, codeG, condG, handG, modeG, actionG, chanG, 'VariableNames', {'subject','condition_code','condition','hand','mode','action','channel'});
outT.n_trials = splitapply(@(x) numel(unique(x)), T.trial, G);
for v = 1:numel(vars)
    outT.([vars{v} '_mean']) = splitapply(@mean, T.(vars{v}), G);
    outT.([vars{v} '_std']) = splitapply(@std, T.(vars{v}), G);
end
writetable(outT, mean_path);
fprintf('ERD/ERS trial features written to %s\n', trial_path);
fprintf('ERD/ERS means written to %s\n', mean_path);

function [hand, mode, action] = condition_factors(code)
    if code <= 6, hand = 'L'; else, hand = 'R'; end
    pair = mod(code-1, 6) + 1;
    if pair <= 2, mode = 'MI'; elseif pair <= 4, mode = 'VMI'; else, mode = 'REAL'; end
    if mod(code,2)==1, action='Open'; else, action='Close'; end
end

function code = epoch_task_code(EEG, tr)
    code = NaN;
    if isfield(EEG, 'epoch') && numel(EEG.epoch) >= tr && isfield(EEG.epoch(tr), 'eventtype')
        et = EEG.epoch(tr).eventtype;
        if ~iscell(et), et = {et}; end
        for i = 1:numel(et)
            t = et{i};
            if isstring(t), t = char(t); end
            if ischar(t)
                tok = regexp(strtrim(t), '^T(\d{2})_task$', 'tokens', 'once');
                if ~isempty(tok), code = str2double(tok{1}); return; end
            end
        end
    end
end

function [mu, beta, total] = fft_bandpowers(x, fs)
    x = x(:); x = x - mean(x);
    n = numel(x);
    win = 0.5 - 0.5*cos(2*pi*(0:n-1)'/(n-1));
    xw = x .* win;
    X = fft(xw);
    P2 = (abs(X).^2) / (fs * sum(win.^2));
    if mod(n,2) == 0
        P1 = P2(1:n/2+1); P1(2:end-1) = 2*P1(2:end-1);
    else
        P1 = P2(1:(n+1)/2); P1(2:end) = 2*P1(2:end);
    end
    f = (0:numel(P1)-1)' * fs / n;
    mu = band_mean(P1, f, 8, 13);
    beta = band_mean(P1, f, 13, 30);
    total = band_mean(P1, f, 8, 30);
end
function p = band_mean(P, f, lo, hi)
    idx = f >= lo & f < hi;
    if ~any(idx), p = NaN; else, p = mean(P(idx)); end
end
