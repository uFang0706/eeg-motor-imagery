clear; clc;
project_dir = '/Users/yuwan/code/eeg';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
ica_dir = fullfile(out_root, '02_ica');
preica_dir = fullfile(out_root, '01_preica');
log_dir = fullfile(out_root, 'logs');
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
addpath('/Users/yuwan/Documents/MATLAB/eeglab');
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>
out_file = fullfile(log_dir, 'ica_output_verification.csv');
fid = fopen(out_file, 'w');
fprintf(fid, 'subject,preica_set,preica_fdt,ica_set,ica_fdt,srate,nbchan,trials,pnts,events,ica_rows,ica_cols,iclabel_csv,ok,message\n');
for i=1:numel(subjects)
    subj = subjects{i};
    pre_set = fullfile(preica_dir, [subj '_preica.set']);
    pre_fdt = fullfile(preica_dir, [subj '_preica.fdt']);
    ica_set = fullfile(ica_dir, [subj '_ica.set']);
    ica_fdt = fullfile(ica_dir, [subj '_ica.fdt']);
    iclabel_csv = fullfile(log_dir, [subj '_iclabel_probabilities.csv']);
    ok = true; msg = 'OK'; srate=NaN; nbchan=NaN; trials=NaN; pnts=NaN; events=NaN; ica_rows=NaN; ica_cols=NaN;
    try
        if exist(pre_set,'file') ~= 2 || exist(pre_fdt,'file') ~= 2 || exist(ica_set,'file') ~= 2 || exist(ica_fdt,'file') ~= 2
            error('missing required output file');
        end
        EEG = pop_loadset('filename', [subj '_ica.set'], 'filepath', ica_dir);
        srate = EEG.srate; nbchan=EEG.nbchan; trials=EEG.trials; pnts=EEG.pnts; events=numel(EEG.event);
        if isempty(EEG.icaweights); error('empty ICA weights'); end
        ica_rows=size(EEG.icaweights,1); ica_cols=size(EEG.icaweights,2);
        if abs(srate-500)>1e-6; error('srate not 500'); end
        if trials ~= 1; error('trials not continuous=1'); end
        if ica_rows < 1 || ica_cols ~= nbchan; error('unexpected ICA weight size'); end
        if exist(iclabel_csv,'file') ~= 2; error('missing ICLabel probability CSV'); end
    catch ME
        ok = false; msg = regexprep(ME.message, '[\r\n,]+', ' ');
    end
    fprintf(fid, '"%s",%d,%d,%d,%d,%.6g,%d,%d,%d,%d,%d,%d,%d,%d,"%s"\n', subj, exist(pre_set,'file')==2, exist(pre_fdt,'file')==2, exist(ica_set,'file')==2, exist(ica_fdt,'file')==2, srate, nbchan, trials, pnts, events, ica_rows, ica_cols, exist(iclabel_csv,'file')==2, ok, msg);
end
fclose(fid);
fprintf('Verification written: %s\n', out_file);
