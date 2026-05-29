% Extract first-pass trial-level and condition-level bandpower features
% from post-ICA auto90 epoched 8-30 Hz datasets.
clear; clc;
project_dir = '/Users/yuwan/code/eeg';
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
log_dir = fullfile(out_root, 'logs');
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
channels_of_interest = {'C3','C4','Cz','FC3','FC4','CP3','CP4'};
condition_names = {'L_MI_Open','L_MI_Close','L_VMI_Open','L_VMI_Close','L_REAL_Open','L_REAL_Close', ...
                   'R_MI_Open','R_MI_Close','R_VMI_Open','R_VMI_Close','R_REAL_Open','R_REAL_Close'};

addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

trial_path = fullfile(log_dir, 'postica_auto90_trial_bandpower.csv');
mean_path = fullfile(log_dir, 'postica_auto90_condition_bandpower_means.csv');
trial_fid = fopen(trial_path, 'w');
fprintf(trial_fid, 'subject,trial,condition_code,condition,channel,mu_8_13,beta_13_30,total_8_30,logvar_task\n');

for s = 1:numel(subjects)
    subj = subjects{s};
    fprintf('Feature extraction %s\n', subj);
    EEG = pop_loadset('filename', [subj '_epoched_8-30_auto90.set'], 'filepath', epoch_dir);
    EEG = eeg_checkset(EEG);
    labels = {EEG.chanlocs.labels};
    chan_idx = [];
    chan_names = {};
    for c = 1:numel(channels_of_interest)
        idx = find(strcmpi(labels, channels_of_interest{c}), 1);
        if ~isempty(idx)
            chan_idx(end+1) = idx; %#ok<AGROW>
            chan_names{end+1} = labels{idx}; %#ok<AGROW>
        end
    end
    if isempty(chan_idx)
        error('No channels of interest found for %s', subj);
    end

    task_idx = find(EEG.times >= 0 & EEG.times < 4000);
    if isempty(task_idx)
        error('No task time samples found for %s', subj);
    end

    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code) || code < 1 || code > 12
            cond = 'UNKNOWN'; code_str = 'NA';
        else
            cond = condition_names{code}; code_str = sprintf('T%02d', code);
        end
        for ci = 1:numel(chan_idx)
            x = double(squeeze(EEG.data(chan_idx(ci), task_idx, tr)));
            [mu, beta, total] = fft_bandpowers(x, EEG.srate);
            lv = log(var(x) + eps);
            fprintf(trial_fid, '"%s",%d,"%s","%s","%s",%.10g,%.10g,%.10g,%.10g\n', ...
                subj, tr, code_str, cond, chan_names{ci}, mu, beta, total, lv);
        end
    end
end
fclose(trial_fid);

% Build condition-level means using MATLAB table utilities.
T = readtable(trial_path, 'TextType', 'string');
[G, subjG, codeG, condG, chanG] = findgroups(T.subject, T.condition_code, T.condition, T.channel);
mu_mean = splitapply(@mean, T.mu_8_13, G);
beta_mean = splitapply(@mean, T.beta_13_30, G);
total_mean = splitapply(@mean, T.total_8_30, G);
logvar_mean = splitapply(@mean, T.logvar_task, G);
n_trials = splitapply(@(x) numel(unique(x)), T.trial, G);
M = table(subjG, codeG, condG, chanG, n_trials, mu_mean, beta_mean, total_mean, logvar_mean, ...
    'VariableNames', {'subject','condition_code','condition','channel','n_trials','mu_8_13_mean','beta_13_30_mean','total_8_30_mean','logvar_task_mean'});
writetable(M, mean_path);

fprintf('Trial bandpower written to %s\n', trial_path);
fprintf('Condition mean bandpower written to %s\n', mean_path);

function code = epoch_task_code(EEG, tr)
    code = NaN;
    types = {};
    if isfield(EEG, 'epoch') && numel(EEG.epoch) >= tr && isfield(EEG.epoch(tr), 'eventtype')
        et = EEG.epoch(tr).eventtype;
        if iscell(et)
            types = et;
        else
            types = {et};
        end
    end
    for i = 1:numel(types)
        t = types{i};
        if isstring(t), t = char(t); end
        if ischar(t)
            tok = regexp(strtrim(t), '^T(\d{2})_task$', 'tokens', 'once');
            if ~isempty(tok)
                code = str2double(tok{1});
                return;
            end
        end
    end
    % fallback: inspect event table indices in epoch if present
end

function [mu, beta, total] = fft_bandpowers(x, fs)
    x = x(:);
    x = x - mean(x);
    n = numel(x);
    win = 0.5 - 0.5*cos(2*pi*(0:n-1)'/(n-1));
    xw = x .* win;
    X = fft(xw);
    P2 = (abs(X).^2) / (fs * sum(win.^2));
    if mod(n,2) == 0
        P1 = P2(1:n/2+1);
        P1(2:end-1) = 2*P1(2:end-1);
    else
        P1 = P2(1:(n+1)/2);
        P1(2:end) = 2*P1(2:end);
    end
    f = (0:numel(P1)-1)' * fs / n;
    mu = band_mean(P1, f, 8, 13);
    beta = band_mean(P1, f, 13, 30);
    total = band_mean(P1, f, 8, 30);
end

function p = band_mean(P, f, lo, hi)
    idx = f >= lo & f < hi;
    if ~any(idx)
        p = NaN;
    else
        p = mean(P(idx));
    end
end
