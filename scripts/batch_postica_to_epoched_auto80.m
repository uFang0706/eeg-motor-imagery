% Batch post-ICA processing for EEG project
% Input:  derivatives/eeglab/02_ica/<subj>_ica.set
% Output: 03_iclabel_auto80, 04_cleaned, 05_epoched, logs
%
% Conservative rule used here:
% - keep original 02_ica checkpoint untouched
% - run/use ICLabel probabilities
% - auto-remove only high-confidence artifacts >=0.80 among Eye/Muscle/Heart/LineNoise/ChannelNoise
%   unless Brain probability >=0.70
% - mark 0.70-0.80 artifacts as manual_review only
% - save all decisions to CSV for audit
% - filter cleaned continuous data to 8-30 Hz
% - add task events at original S/R 1..12 latency + 2 seconds
% - epoch [-1 4] around Tnn_task and baseline [-1000 0] ms

clear; clc;

project_dir = '/Users/yuwan/code/eeg';
eeglab_dir  = '/Users/yuwan/Documents/MATLAB/eeglab';
out_root    = fullfile(project_dir, 'derivatives', 'eeglab');

ica_dir     = fullfile(out_root, '02_ica');
iclabel_dir = fullfile(out_root, '03_iclabel_auto80');
clean_dir   = fullfile(out_root, '04_cleaned');
epoch_dir   = fullfile(out_root, '05_epoched');
log_dir     = fullfile(out_root, 'logs');

if ~exist(iclabel_dir, 'dir'), mkdir(iclabel_dir); end
if ~exist(clean_dir, 'dir'), mkdir(clean_dir); end
if ~exist(epoch_dir, 'dir'), mkdir(epoch_dir); end
if ~exist(log_dir, 'dir'), mkdir(log_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

required = {'pop_loadset','pop_saveset','pop_subcomp','pop_eegfiltnew','pop_epoch','pop_rmbase'};
for r = 1:numel(required)
    if isempty(which(required{r}))
        error('Missing required EEGLAB function: %s', required{r});
    end
end
if isempty(which('iclabel'))
    error('Missing ICLabel function: iclabel');
end

summary_path = fullfile(log_dir, 'postica_auto80_summary.csv');
event_counts_path = fullfile(log_dir, 'postica_auto80_event_counts.csv');
summary_fid = fopen(summary_path, 'w');
fprintf(summary_fid, 'subject,status,message,n_components,n_auto_remove,n_manual_review,auto_remove_components,manual_review_components,n_task_events_added,n_epochs,srate,nbchan,pnts\n');
event_fid = fopen(event_counts_path, 'w');
fprintf(event_fid, 'subject,T01,T02,T03,T04,T05,T06,T07,T08,T09,T10,T11,T12,total_task_events_added,n_epochs,status\n');

for s = 1:numel(subjects)
    subj = subjects{s};
    fprintf('\n===== [%d/%d] %s =====\n', s, numel(subjects), subj);
    try
        EEG = pop_loadset('filename', [subj '_ica.set'], 'filepath', ica_dir);
        EEG = eeg_checkset(EEG);
        if abs(EEG.srate - 500) > 1e-6
            error('Unexpected sampling rate %.6f for %s', EEG.srate, subj);
        end
        if isempty(EEG.icaweights)
            error('Missing ICA weights for %s', subj);
        end

        % Ensure ICLabel exists in dataset.
        has_iclabel = isfield(EEG, 'etc') && isfield(EEG.etc, 'ic_classification') && ...
            isfield(EEG.etc.ic_classification, 'ICLabel') && ...
            isfield(EEG.etc.ic_classification.ICLabel, 'classifications');
        if ~has_iclabel
            fprintf('Running ICLabel for %s...\n', subj);
            EEG = iclabel(EEG);
            EEG = eeg_checkset(EEG);
        end

        probs = EEG.etc.ic_classification.ICLabel.classifications;
        ncomp = size(probs, 1);
        Brain = probs(:,1); Muscle = probs(:,2); Eye = probs(:,3); Heart = probs(:,4);
        LineNoise = probs(:,5); ChannelNoise = probs(:,6); Other = probs(:,7);

        high_artifact = (Muscle >= 0.80) | (Eye >= 0.80) | (Heart >= 0.80) | ...
                        (LineNoise >= 0.80) | (ChannelNoise >= 0.80);
        suspicious_artifact = ((Muscle >= 0.70 & Muscle < 0.80) | ...
                               (Eye >= 0.70 & Eye < 0.80) | ...
                               (Heart >= 0.70 & Heart < 0.80) | ...
                               (LineNoise >= 0.70 & LineNoise < 0.80) | ...
                               (ChannelNoise >= 0.70 & ChannelNoise < 0.80));
        auto_remove = find(high_artifact & Brain < 0.70)';
        manual_review = find((suspicious_artifact | (high_artifact & Brain >= 0.70)) & ~ismember((1:ncomp)', auto_remove'))';

        suggested_action = strings(ncomp,1);
        suggested_action(:) = "keep";
        if ~isempty(auto_remove), suggested_action(auto_remove) = "auto_remove_high_conf_artifact"; end
        if ~isempty(manual_review), suggested_action(manual_review) = "manual_review_suspicious"; end

        component = (1:ncomp)';
        T = table(repmat(string(subj), ncomp, 1), component, Brain, Muscle, Eye, Heart, LineNoise, ChannelNoise, Other, suggested_action, ...
            'VariableNames', {'subject','component','Brain','Muscle','Eye','Heart','LineNoise','ChannelNoise','Other','suggested_action'});
        writetable(T, fullfile(log_dir, [subj '_iclabel_components_auto80.csv']));

        % Save ICLabel checkpoint before removing anything.
        EEG = pop_saveset(EEG, 'filename', [subj '_iclabel.set'], 'filepath', iclabel_dir);

        EEG_clean = EEG;
        if ~isempty(auto_remove)
            fprintf('Removing ICs for %s: %s\n', subj, join_ints(auto_remove));
            EEG_clean = pop_subcomp(EEG_clean, auto_remove, 0);
            EEG_clean = eeg_checkset(EEG_clean);
        else
            fprintf('No high-confidence ICs removed for %s.\n', subj);
        end
        EEG_clean.setname = [subj '_cleaned_auto80'];
        EEG_clean = pop_saveset(EEG_clean, 'filename', [subj '_cleaned_auto80.set'], 'filepath', clean_dir);

        % Main analysis band: 8-30 Hz.
        EEG_filt = pop_eegfiltnew(EEG_clean, 'locutoff', 8, 'hicutoff', 30);
        EEG_filt.setname = [subj '_cleaned_auto80_8-30'];
        EEG_filt = eeg_checkset(EEG_filt);
        EEG_filt = pop_saveset(EEG_filt, 'filename', [subj '_cleaned_auto80_8-30.set'], 'filepath', clean_dir);

        [EEG_events, counts] = add_task_events_shifted(EEG_filt, 2.0);
        task_types = arrayfun(@(k) sprintf('T%02d_task', k), 1:12, 'UniformOutput', false);
        n_added = sum(counts);
        if n_added == 0
            error('No S/R 1..12 task events found after normalization for %s', subj);
        end

        EEG_epoch = pop_epoch(EEG_events, task_types, [-1 4], 'epochinfo', 'yes');
        EEG_epoch = eeg_checkset(EEG_epoch);
        EEG_epoch = pop_rmbase(EEG_epoch, [-1000 0]);
        EEG_epoch.setname = [subj '_epoched_8-30_auto80'];
        EEG_epoch = eeg_checkset(EEG_epoch);
        EEG_epoch = pop_saveset(EEG_epoch, 'filename', [subj '_epoched_8-30_auto80.set'], 'filepath', epoch_dir);

        removed_str = join_ints(auto_remove);
        review_str = join_ints(manual_review);
        fprintf(summary_fid, '"%s","OK","processed",%d,%d,%d,"%s","%s",%d,%d,%.6f,%d,%d\n', ...
            subj, ncomp, numel(auto_remove), numel(manual_review), removed_str, review_str, n_added, EEG_epoch.trials, EEG_epoch.srate, EEG_epoch.nbchan, EEG_epoch.pnts);
        fprintf(event_fid, '"%s",%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,"OK"\n', ...
            subj, counts(1), counts(2), counts(3), counts(4), counts(5), counts(6), counts(7), counts(8), counts(9), counts(10), counts(11), counts(12), n_added, EEG_epoch.trials);

    catch ME
        msg = strrep(ME.message, '"', '''');
        fprintf(2, 'ERROR processing %s: %s\n', subj, msg);
        fprintf(summary_fid, '"%s","ERROR","%s",,,,,,,,,,\n', subj, msg);
        fprintf(event_fid, '"%s",,,,,,,,,,,,,,"ERROR"\n', subj);
    end
end

fclose(summary_fid);
fclose(event_fid);
fprintf('\nPost-ICA auto80 summary written to %s\n', summary_path);
fprintf('Event counts written to %s\n', event_counts_path);

function out = join_ints(vals)
    if isempty(vals)
        out = '';
    else
        out = strjoin(arrayfun(@num2str, vals, 'UniformOutput', false), ';');
    end
end

function [EEG, counts] = add_task_events_shifted(EEG, shift_seconds)
    counts = zeros(1,12);
    original_events = EEG.event;
    n0 = numel(original_events);
    for i = 1:n0
        etype = original_events(i).type;
        code = parse_task_code(etype);
        if ~isnan(code) && code >= 1 && code <= 12
            new_latency = double(original_events(i).latency) + shift_seconds * EEG.srate;
            if new_latency > 1 && new_latency <= EEG.pnts
                new_event = original_events(i);
                new_event.type = sprintf('T%02d_task', code);
                new_event.latency = new_latency;
                if isfield(new_event, 'duration')
                    new_event.duration = 0;
                end
                EEG.event(end+1) = new_event; %#ok<AGROW>
                counts(code) = counts(code) + 1;
            end
        end
    end
    EEG = eeg_checkset(EEG, 'eventconsistency');
end

function code = parse_task_code(etype)
    code = NaN;
    if isnumeric(etype)
        val = etype;
        if isscalar(val) && val >= 1 && val <= 12
            code = double(val);
        end
        return;
    end
    if isstring(etype)
        etype = char(etype);
    end
    if ~ischar(etype)
        return;
    end
    s = strtrim(etype);
    % Avoid re-processing task events if script is ever run on downstream outputs.
    if contains(s, '_task') || startsWith(s, 'T')
        return;
    end
    % Match BrainVision-like forms such as 'S  1', 'S 1', 'Stimulus/S 1', 'R 12'.
    tok = regexp(s, '(?i)(?:^|[^A-Za-z])(S|R)\s*0*([1-9]|1[0-2])(?:\D|$)', 'tokens', 'once');
    if ~isempty(tok)
        code = str2double(tok{2});
        return;
    end
    % Fallback: pure numeric string 1..12.
    tok2 = regexp(s, '^0*([1-9]|1[0-2])$', 'tokens', 'once');
    if ~isempty(tok2)
        code = str2double(tok2{1});
    end
end
