% Batch process recommended BrainVision EEG subjects to ICA checkpoints.
% Follows /Users/yuwan/code/eeg/EEGLAB_500Hz_processing_plan.md:
% 500 Hz, remove x/y/z_dir, standard chanlocs, 1 Hz high-pass only,
% conservative clean_rawdata/ASR, interpolate bad channels, average reference,
% runica extended, save *_preica.set and *_ica.set before any IC rejection.
%
% This script intentionally reprocesses existing outputs by default so that
% all subjects use the current verified cleaning policy.

clear; clc;

project_dir = '/Users/yuwan/code/eeg';
raw_dir     = fullfile(project_dir, 'Test_data_verify');
out_root    = fullfile(project_dir, 'derivatives', 'eeglab');

% Recommended=YES prefixes from subject_manifest_duplicate_check.csv.
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

% Path B / FC2 finding: clean_channels RANSAC did not flag FC2, but
% LineNoiseCriterion=4 did (znoise=6.4). For this batch, keep RANSAC channel
% correlation screening but disable automatic line-noise channel deletion;
% line-noise outliers should be logged/QC-reviewed, not hard-removed.
force_reprocess = true;
line_noise_criterion = 'off';

preica_dir = fullfile(out_root, '01_preica');
ica_dir    = fullfile(out_root, '02_ica');
qc_dir     = fullfile(out_root, 'qc');
log_dir    = fullfile(out_root, 'logs');
script_dir = fullfile(project_dir, 'scripts');

dirs = {preica_dir, ica_dir, qc_dir, log_dir, script_dir};
for i = 1:numel(dirs)
    if ~exist(dirs{i}, 'dir'); mkdir(dirs{i}); end
end

addpath('/Users/yuwan/Documents/MATLAB/eeglab');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

required = {'pop_loadbv','pop_eegfiltnew','clean_artifacts','pop_runica'};
for i = 1:numel(required)
    fprintf('which(%s) = %s\n', required{i}, which(required{i}));
    assert(~isempty(which(required{i})), 'Missing required EEGLAB function/plugin: %s', required{i});
end
has_iclabel = ~isempty(which('iclabel'));
fprintf('iclabel available: %d (%s)\n', has_iclabel, which('iclabel'));

summary_file = fullfile(log_dir, 'batch_to_ica_summary.csv');
fid_summary = fopen(summary_file, 'w');
fprintf(fid_summary, 'subject,status,message,raw_srate,final_srate,raw_nbchan,final_nbchan,pnts,events,bad_channels,ica_rows,ica_cols,start_time,end_time\n');
fclose(fid_summary);

for si = 1:numel(subjects)
    subj = subjects{si};
    log_file = fullfile(log_dir, [subj '_processing_log.txt']);
    start_time = datestr(now, 'yyyy-mm-dd HH:MM:SS');
    status = 'ERROR'; message = ''; raw_srate = NaN; final_srate = NaN; raw_nbchan = NaN; final_nbchan = NaN; pnts = NaN; nevents = NaN; ica_rows = NaN; ica_cols = NaN; bad_channels = {};

    ica_path = fullfile(ica_dir, [subj '_ica.set']);
    if ~force_reprocess && exist(ica_path, 'file') == 2
        fprintf('\n=== %s already has ICA output; verifying/skipping ===\n', subj);
        try
            EEGv = pop_loadset('filename', [subj '_ica.set'], 'filepath', ica_dir);
            status = 'SKIP_EXISTS'; message = 'existing ICA set verified';
            final_srate = EEGv.srate; final_nbchan = EEGv.nbchan; pnts = EEGv.pnts; nevents = numel(EEGv.event);
            if ~isempty(EEGv.icaweights); ica_rows = size(EEGv.icaweights,1); ica_cols = size(EEGv.icaweights,2); end
        catch ME
            status = 'ERROR'; message = ['existing ICA set failed verification: ' ME.message];
        end
        append_summary(summary_file, subj, status, message, raw_srate, final_srate, raw_nbchan, final_nbchan, pnts, nevents, bad_channels, ica_rows, ica_cols, start_time, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
        continue;
    end

    if force_reprocess
        cleanup_subject_outputs(preica_dir, ica_dir, log_dir, subj);
    end

    diary(log_file);
    fprintf('\n=== %s processing started at %s ===\n', subj, start_time);
    try
        vhdr_file = [subj '.vhdr'];
        assert(exist(fullfile(raw_dir, vhdr_file), 'file') == 2, 'Missing vhdr: %s', fullfile(raw_dir, vhdr_file));

        fprintf('\n[1] Importing BrainVision: %s\n', vhdr_file);
        EEG = pop_loadbv(raw_dir, vhdr_file);
        EEG.setname = [subj '_raw'];
        EEG = eeg_checkset(EEG);
        raw_srate = EEG.srate; raw_nbchan = EEG.nbchan; nevents = numel(EEG.event);
        fprintf('Imported: nbchan=%d, pnts=%d, trials=%d, srate=%.3f, events=%d\n', EEG.nbchan, EEG.pnts, EEG.trials, EEG.srate, numel(EEG.event));

        fprintf('\n[2] Resampling/checking 500 Hz\n');
        if abs(EEG.srate - 500) > 1e-6
            fprintf('Resampling %.3f Hz -> 500 Hz\n', EEG.srate);
            EEG = pop_resample(EEG, 500);
            EEG = eeg_checkset(EEG);
        else
            fprintf('Already 500 Hz; no resampling.\n');
        end
        assert(abs(EEG.srate - 500) < 1e-6, 'Sampling rate is not 500 Hz after resampling.');

        fprintf('\n[3] Removing non-EEG channels if present\n');
        remove_labels = {'x_dir','y_dir','z_dir'};
        labels = {EEG.chanlocs.labels};
        rm_present = intersect(remove_labels, labels, 'stable');
        fprintf('Channels before remove: %d\n', EEG.nbchan);
        fprintf('Non-EEG channels found: %s\n', strjoin(rm_present, ', '));
        if ~isempty(rm_present)
            EEG = pop_select(EEG, 'nochannel', rm_present);
            EEG = eeg_checkset(EEG);
        end
        fprintf('Channels after remove: %d\n', EEG.nbchan);

        fprintf('\n[4] Loading standard channel locations\n');
        eeglab_dir = fileparts(which('eeglab'));
        chanloc_file = fullfile(eeglab_dir, 'functions', 'supportfiles', 'Standard-10-5-Cap385_witheog.elp');
        fprintf('Channel lookup file: %s\n', chanloc_file);
        assert(exist(chanloc_file, 'file') == 2, 'Missing standard chanloc file');
        EEG = pop_chanedit(EEG, 'lookup', chanloc_file);
        EEG = eeg_checkset(EEG);
        orig_chanlocs = EEG.chanlocs;
        fprintf('Loaded chanlocs for %d EEG channels.\n', numel(orig_chanlocs));

        fprintf('\n[5] 1 Hz high-pass; no low-pass\n');
        EEG = pop_eegfiltnew(EEG, 'locutoff', 1);
        EEG.setname = [subj '_hp1'];
        EEG = eeg_checkset(EEG);

        fprintf('\n[6] Conservative clean_rawdata/ASR\n');
        labels_before_clean = {EEG.chanlocs.labels};
        EEG_clean = clean_artifacts(EEG, ...
            'FlatlineCriterion', 5, ...
            'ChannelCriterion', 0.8, ...
            'LineNoiseCriterion', line_noise_criterion, ...
            'Highpass', 'off', ...
            'BurstCriterion', 20, ...
            'WindowCriterion', 'off', ...
            'BurstRejection', 'off');
        EEG_clean = eeg_checkset(EEG_clean);
        labels_after_clean = {EEG_clean.chanlocs.labels};
        bad_channels = setdiff(labels_before_clean, labels_after_clean, 'stable');
        fprintf('Channels before clean: %d; after clean: %d\n', numel(labels_before_clean), numel(labels_after_clean));
        fprintf('Bad/removed channels by clean_rawdata: %s\n', strjoin(bad_channels, ', '));

        bad_ch_file = fullfile(log_dir, [subj '_bad_channels.txt']);
        fid = fopen(bad_ch_file, 'w');
        if isempty(bad_channels)
            fprintf(fid, '\n');
        else
            fprintf(fid, '%s\n', bad_channels{:});
        end
        fclose(fid);

        EEG = EEG_clean;

        fprintf('\n[7] Interpolating removed bad channels if any\n');
        if EEG.nbchan < numel(orig_chanlocs)
            EEG = pop_interp(EEG, orig_chanlocs, 'spherical');
            EEG = eeg_checkset(EEG);
            fprintf('Interpolated back to %d channels.\n', EEG.nbchan);
        else
            fprintf('No channel interpolation needed.\n');
        end

        fprintf('\n[8] Common average reference\n');
        EEG = pop_reref(EEG, []);
        EEG.setname = [subj '_preica'];
        EEG = eeg_checkset(EEG);

        fprintf('\n[9] Saving pre-ICA dataset\n');
        EEG = pop_saveset(EEG, 'filename', [subj '_preica.set'], 'filepath', preica_dir);
        fprintf('Saved: %s\n', fullfile(preica_dir, [subj '_preica.set']));

        fprintf('\n[10] Running runica extended\n');
        sample_pnts = min(EEG.pnts, 50000);
        data_rank = rank(double(EEG.data(:, 1:sample_pnts)));
        data_rank = min(data_rank, EEG.nbchan - 1);
        fprintf('Estimated PCA rank for ICA: %d (nbchan=%d, sample_pnts=%d)\n', data_rank, EEG.nbchan, sample_pnts);
        EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'pca', data_rank);
        EEG.setname = [subj '_ica'];
        EEG = eeg_checkset(EEG);
        ica_rows = size(EEG.icaweights,1); ica_cols = size(EEG.icaweights,2);
        fprintf('ICA complete: weights size = %dx%d\n', ica_rows, ica_cols);

        if has_iclabel
            fprintf('\n[10b] Running ICLabel classification (no rejection)\n');
            EEG = iclabel(EEG);
            probs = EEG.etc.ic_classification.ICLabel.classifications;
            classes = EEG.etc.ic_classification.ICLabel.classes;
            iclabel_file = fullfile(log_dir, [subj '_iclabel_probabilities.csv']);
            fid = fopen(iclabel_file, 'w');
            fprintf(fid, 'component');
            for ci = 1:numel(classes); fprintf(fid, ',%s', classes{ci}); end
            fprintf(fid, '\n');
            for comp = 1:size(probs,1)
                fprintf(fid, '%d', comp);
                for ci = 1:size(probs,2); fprintf(fid, ',%.6f', probs(comp,ci)); end
                fprintf(fid, '\n');
            end
            fclose(fid);
            fprintf('Saved ICLabel probabilities: %s\n', iclabel_file);
        end

        fprintf('\n[11] Saving ICA dataset before component rejection\n');
        EEG = pop_saveset(EEG, 'filename', [subj '_ica.set'], 'filepath', ica_dir);
        final_srate = EEG.srate; final_nbchan = EEG.nbchan; pnts = EEG.pnts; nevents = numel(EEG.event);
        fprintf('Saved: %s\n', fullfile(ica_dir, [subj '_ica.set']));

        status = 'OK'; message = 'processed to ICA';
        fprintf('\n=== %s processing finished at %s ===\n', subj, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
    catch ME
        status = 'ERROR';
        message = regexprep(ME.message, '[\r\n,]+', ' ');
        fprintf(2, '\nERROR processing %s: %s\n', subj, getReport(ME, 'extended', 'hyperlinks', 'off'));
    end
    diary off;
    append_summary(summary_file, subj, status, message, raw_srate, final_srate, raw_nbchan, final_nbchan, pnts, nevents, bad_channels, ica_rows, ica_cols, start_time, datestr(now, 'yyyy-mm-dd HH:MM:SS'));
end

fprintf('\nBatch summary written to %s\n', summary_file);

function cleanup_subject_outputs(preica_dir, ica_dir, log_dir, subj)
    files = { ...
        fullfile(preica_dir, [subj '_preica.set']), fullfile(preica_dir, [subj '_preica.fdt']), ...
        fullfile(ica_dir,    [subj '_ica.set']),    fullfile(ica_dir,    [subj '_ica.fdt']), ...
        fullfile(log_dir,    [subj '_processing_log.txt']), ...
        fullfile(log_dir,    [subj '_bad_channels.txt']), ...
        fullfile(log_dir,    [subj '_iclabel_probabilities.csv'])};
    for fi = 1:numel(files)
        if exist(files{fi}, 'file') == 2
            delete(files{fi});
        end
    end
end

function append_summary(summary_file, subj, status, message, raw_srate, final_srate, raw_nbchan, final_nbchan, pnts, nevents, bad_channels, ica_rows, ica_cols, start_time, end_time)
    fid = fopen(summary_file, 'a');
    if fid < 0; error('Cannot open summary file: %s', summary_file); end
    bad = strjoin(bad_channels, ';');
    vals = {subj,status,message,num2str(raw_srate),num2str(final_srate),num2str(raw_nbchan),num2str(final_nbchan),num2str(pnts),num2str(nevents),bad,num2str(ica_rows),num2str(ica_cols),start_time,end_time};
    for vi = 1:numel(vals)
        s = vals{vi};
        s = strrep(s, '"', '""');
        fprintf(fid, '"%s"', s);
        if vi < numel(vals); fprintf(fid, ','); else; fprintf(fid, '\n'); end
    end
    fclose(fid);
end
