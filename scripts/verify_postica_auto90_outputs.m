% Verify post-ICA auto90 outputs
clear; clc;
project_dir = '/Users/yuwan/code/eeg';
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
clean_dir = fullfile(out_root, '04_cleaned');
epoch_dir = fullfile(out_root, '05_epoched');
log_dir = fullfile(out_root, 'logs');
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>
verify_path = fullfile(log_dir, 'postica_auto90_verification.csv');
fid = fopen(verify_path, 'w');
fprintf(fid, 'subject,cleaned_exists,filtered_exists,epoched_exists,srate,nbchan,trials,pnts,events,status,message\n');
for i = 1:numel(subjects)
    subj = subjects{i};
    try
        cleaned = fullfile(clean_dir, [subj '_cleaned_auto90.set']);
        filtered = fullfile(clean_dir, [subj '_cleaned_auto90_8-30.set']);
        epoched = fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']);
        ce = exist(cleaned, 'file') == 2;
        fe = exist(filtered, 'file') == 2;
        ee = exist(epoched, 'file') == 2;
        if ~(ce && fe && ee)
            error('Missing one or more output files');
        end
        EEG = pop_loadset('filename', [subj '_epoched_8-30_auto90.set'], 'filepath', epoch_dir);
        EEG = eeg_checkset(EEG);
        status = 'OK'; msg = 'verified';
        if abs(EEG.srate - 500) > 1e-6 || EEG.nbchan ~= 32 || EEG.trials < 1 || EEG.pnts ~= 2500
            status = 'WARN'; msg = 'unexpected dimensions';
        end
        fprintf(fid, '"%s",%d,%d,%d,%.6f,%d,%d,%d,%d,"%s","%s"\n', subj, ce, fe, ee, EEG.srate, EEG.nbchan, EEG.trials, EEG.pnts, numel(EEG.event), status, msg);
    catch ME
        msg = strrep(ME.message, '"', '''');
        fprintf(fid, '"%s",0,0,0,,,,,"ERROR","%s"\n', subj, msg);
    end
end
fclose(fid);
fprintf('Verification written to %s\n', verify_path);
