% Process one pilot subject (sub001) to ICA saved set.
% Frozen plan: 500 Hz, remove x/y/z_dir, standard chanlocs, 1 Hz high-pass,
% conservative clean_rawdata/ASR, interpolate bad channels, average reference,
% runica extended, save pre-ICA and ICA .set files.

clear; clc;

project_dir = '/Users/yuwan/code/eeg';
raw_dir     = fullfile(project_dir, 'Test_data_verify');
out_root    = fullfile(project_dir, 'derivatives', 'eeglab');
subj        = 'sub001';

preica_dir = fullfile(out_root, '01_preica');
ica_dir    = fullfile(out_root, '02_ica');
qc_dir     = fullfile(out_root, 'qc');
log_dir    = fullfile(out_root, 'logs');
script_dir = fullfile(project_dir, 'scripts');

dirs = {preica_dir, ica_dir, qc_dir, log_dir, script_dir};
for i = 1:numel(dirs)
    if ~exist(dirs{i}, 'dir'); mkdir(dirs{i}); end
end

log_file = fullfile(log_dir, [subj '_processing_log.txt']);
diary(log_file);
fprintf('=== %s processing started at %s ===\n', subj, datestr(now));

% Add EEGLAB and start nogui.
addpath('/Users/yuwan/Documents/MATLAB/eeglab');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

% Verify required functions.
required = {'pop_loadbv','pop_eegfiltnew','clean_artifacts','pop_runica'};
for i = 1:numel(required)
    fprintf('which(%s) = %s\n', required{i}, which(required{i}));
    assert(~isempty(which(required{i})), 'Missing required EEGLAB function/plugin: %s', required{i});
end

% Paths.
vhdr_file = [subj '.vhdr'];
assert(exist(fullfile(raw_dir, vhdr_file), 'file') == 2, 'Missing vhdr: %s', fullfile(raw_dir, vhdr_file));

% 1. Import BrainVision continuous data.
fprintf('\n[1] Importing BrainVision: %s\n', vhdr_file);
EEG = pop_loadbv(raw_dir, vhdr_file);
EEG.setname = [subj '_raw'];
EEG = eeg_checkset(EEG);
fprintf('Imported: nbchan=%d, pnts=%d, trials=%d, srate=%.3f, events=%d\n', EEG.nbchan, EEG.pnts, EEG.trials, EEG.srate, numel(EEG.event));

% 2. Standardize sampling rate to 500 Hz.
fprintf('\n[2] Resampling/checking 500 Hz\n');
if abs(EEG.srate - 500) > 1e-6
    fprintf('Resampling %.3f Hz -> 500 Hz\n', EEG.srate);
    EEG = pop_resample(EEG, 500);
    EEG = eeg_checkset(EEG);
else
    fprintf('Already 500 Hz; no resampling.\n');
end
assert(abs(EEG.srate - 500) < 1e-6, 'Sampling rate is not 500 Hz after resampling.');

% 3. Remove non-EEG accelerometer/direction channels.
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

% 4. Load standard channel locations.
fprintf('\n[4] Loading standard channel locations\n');
eeglab_dir = fileparts(which('eeglab'));
chanloc_file = fullfile(eeglab_dir, 'functions', 'supportfiles', 'Standard-10-5-Cap385_witheog.elp');
fprintf('Channel lookup file: %s\n', chanloc_file);
assert(exist(chanloc_file, 'file') == 2, 'Missing standard chanloc file');
EEG = pop_chanedit(EEG, 'lookup', chanloc_file);
EEG = eeg_checkset(EEG);
orig_chanlocs = EEG.chanlocs; % full EEG channel template before cleaning
fprintf('Loaded chanlocs for %d EEG channels.\n', numel(orig_chanlocs));

% 5. ICA-prep high-pass filtering at 1 Hz; no low-pass.
fprintf('\n[5] 1 Hz high-pass; no low-pass\n');
EEG = pop_eegfiltnew(EEG, 'locutoff', 1);
EEG.setname = [subj '_hp1'];
EEG = eeg_checkset(EEG);

% 6. Conservative clean_rawdata/ASR.
% Disable its own high-pass because we already applied 1 Hz high-pass.
% Use conservative BurstCriterion=20 and do not reject windows at this stage.
fprintf('\n[6] Conservative clean_rawdata/ASR\n');
labels_before_clean = {EEG.chanlocs.labels};
EEG_clean = clean_artifacts(EEG, ...
    'FlatlineCriterion', 5, ...
    'ChannelCriterion', 0.8, ...
    'LineNoiseCriterion', 4, ...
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
fprintf(fid, '%s\n', bad_channels{:});
fclose(fid);

EEG = EEG_clean;

% 7. Interpolate removed channels back to original EEG montage if needed.
fprintf('\n[7] Interpolating removed bad channels if any\n');
if EEG.nbchan < numel(orig_chanlocs)
    EEG = pop_interp(EEG, orig_chanlocs, 'spherical');
    EEG = eeg_checkset(EEG);
    fprintf('Interpolated back to %d channels.\n', EEG.nbchan);
else
    fprintf('No channel interpolation needed.\n');
end

% 8. Common average reference after bad channel handling/interpolation.
fprintf('\n[8] Common average reference\n');
EEG = pop_reref(EEG, []);
EEG.setname = [subj '_preica'];
EEG = eeg_checkset(EEG);

% 9. Save pre-ICA dataset.
fprintf('\n[9] Saving pre-ICA dataset\n');
EEG = pop_saveset(EEG, 'filename', [subj '_preica.set'], 'filepath', preica_dir);
preica_path = fullfile(preica_dir, [subj '_preica.set']);
fprintf('Saved: %s\n', preica_path);

% 10. Estimate rank and run ICA.
fprintf('\n[10] Running runica extended\n');
sample_pnts = min(EEG.pnts, 50000);
data_rank = rank(double(EEG.data(:, 1:sample_pnts)));
data_rank = min(data_rank, EEG.nbchan - 1); % average reference typically reduces rank by 1
fprintf('Estimated PCA rank for ICA: %d (nbchan=%d, sample_pnts=%d)\n', data_rank, EEG.nbchan, sample_pnts);
EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'pca', data_rank);
EEG.setname = [subj '_ica'];
EEG = eeg_checkset(EEG);
fprintf('ICA complete: weights size = %dx%d\n', size(EEG.icaweights,1), size(EEG.icaweights,2));

% 11. Save ICA dataset before any component rejection.
fprintf('\n[11] Saving ICA dataset before component rejection\n');
EEG = pop_saveset(EEG, 'filename', [subj '_ica.set'], 'filepath', ica_dir);
ica_path = fullfile(ica_dir, [subj '_ica.set']);
fprintf('Saved: %s\n', ica_path);

fprintf('\n=== %s processing finished at %s ===\n', subj, datestr(now));
diary off;
