% Verify final EEGLAB batch outputs after full BrainVision -> preICA -> ICA run.
% Writes a clean verification CSV independent of the append-only batch summary.

project_dir = '/Users/yuwan/code/eeg';
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
preica_dir = fullfile(project_dir, 'derivatives', 'eeglab', '01_preica');
ica_dir = fullfile(project_dir, 'derivatives', 'eeglab', '02_ica');
log_dir = fullfile(project_dir, 'derivatives', 'eeglab', 'logs');
out_csv = fullfile(log_dir, 'batch_to_ica_final_verification.csv');
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU,NASGU>

fid = fopen(out_csv, 'w');
assert(fid > 0, 'Cannot write %s', out_csv);
fprintf(fid, 'subject,preica_exists,ica_exists,srate,nbchan,trials,pnts,events,ica_rows,ica_cols,fc2_present,bad_channels,status,message\n');

for si = 1:numel(subjects)
    subj = subjects{si};
    preica_path = fullfile(preica_dir, [subj '_preica.set']);
    ica_path = fullfile(ica_dir, [subj '_ica.set']);
    bad_path = fullfile(log_dir, [subj '_bad_channels.txt']);
    preica_exists = exist(preica_path, 'file') == 2;
    ica_exists = exist(ica_path, 'file') == 2;
    srate = NaN; nbchan = NaN; trials = NaN; pnts = NaN; events = NaN;
    ica_rows = NaN; ica_cols = NaN; fc2_present = false;
    status = 'ERROR'; message = '';
    bad_channels = '';
    try
        if exist(bad_path, 'file') == 2
            bad_channels = strtrim(fileread(bad_path));
            bad_channels = strrep(bad_channels, newline, ';');
            bad_channels = strrep(bad_channels, ',', ';');
        end
        assert(preica_exists, 'missing preICA set');
        assert(ica_exists, 'missing ICA set');
        EEG = pop_loadset('filename', [subj '_ica.set'], 'filepath', ica_dir);
        EEG = eeg_checkset(EEG);
        srate = EEG.srate;
        nbchan = EEG.nbchan;
        trials = EEG.trials;
        pnts = EEG.pnts;
        events = numel(EEG.event);
        [ica_rows, ica_cols] = size(EEG.icaweights);
        labels = {EEG.chanlocs.labels};
        fc2_present = any(strcmpi(labels, 'FC2'));
        assert(abs(srate - 500) < 1e-6, 'srate not 500');
        assert(nbchan == 32, 'nbchan not 32');
        assert(trials == 1, 'trials not 1');
        assert(~isempty(EEG.icaweights), 'empty ICA weights');
        assert(ica_rows == 31 && ica_cols == 32, 'unexpected ICA weights size');
        assert(fc2_present, 'FC2 missing after final interpolation/output');
        status = 'OK'; message = 'verified';
    catch ME
        message = ME.message;
    end
    fprintf(fid, '"%s",%d,%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%d,"%s","%s","%s"\n', ...
        subj, preica_exists, ica_exists, srate, nbchan, trials, pnts, events, ica_rows, ica_cols, fc2_present, bad_channels, status, message);
end

fclose(fid);
fprintf('FINAL_VERIFICATION_CSV=%s\n', out_csv);
