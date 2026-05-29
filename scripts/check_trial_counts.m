epoch_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

fprintf('%-10s %6s %6s %6s %6s %6s %6s\n', ...
    'Subject','L_MI','L_VMI','L_REAL','R_MI','R_VMI','R_REAL');
tot_L_MI=0; tot_L_VMI=0; tot_L_REAL=0;
tot_R_MI=0; tot_R_VMI=0; tot_R_REAL=0;

for s = 1:numel(subjects)
    subj = subjects{s};
    EEG = fast_load_epoched_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    L_MI=0; L_VMI=0; L_REAL=0; R_MI=0; R_VMI=0; R_REAL=0;
    for tr = 1:EEG.trials
        code = epoch_task_code(EEG, tr);
        if isnan(code), continue; end
        pair = mod(code-1, 6) + 1;
        if code <= 6
            if pair<=2, L_MI=L_MI+1; elseif pair<=4, L_VMI=L_VMI+1; else, L_REAL=L_REAL+1; end
        else
            if pair<=2, R_MI=R_MI+1; elseif pair<=4, R_VMI=R_VMI+1; else, R_REAL=R_REAL+1; end
        end
    end
    fprintf('%-10s %6d %6d %6d %6d %6d %6d\n', subj, L_MI,L_VMI,L_REAL,R_MI,R_VMI,R_REAL);
    tot_L_MI=tot_L_MI+L_MI; tot_L_VMI=tot_L_VMI+L_VMI; tot_L_REAL=tot_L_REAL+L_REAL;
    tot_R_MI=tot_R_MI+R_MI; tot_R_VMI=tot_R_VMI+R_VMI; tot_R_REAL=tot_R_REAL+R_REAL;
end
fprintf('%-10s %6d %6d %6d %6d %6d %6d\n', 'TOTAL', tot_L_MI,tot_L_VMI,tot_L_REAL,tot_R_MI,tot_R_VMI,tot_R_REAL);
fprintf('\nLeft total = %d, Right total = %d\n', tot_L_MI+tot_L_VMI+tot_L_REAL, tot_R_MI+tot_R_VMI+tot_R_REAL);

function EEG = fast_load_epoched_set(set_path)
    S = load(set_path, '-mat');
    if isfield(S, 'EEG'), EEG = S.EEG; else, EEG = S; end
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(fileparts(set_path), char(EEG.data));
        fid = fopen(fdt_path, 'rb', 'ieee-le');
        raw = fread(fid, [EEG.nbchan, EEG.pnts*EEG.trials], 'float32=>double');
        fclose(fid);
        EEG.data = reshape(raw, [EEG.nbchan, EEG.pnts, EEG.trials]);
    end
end

function code = epoch_task_code(EEG, tr)
    code = NaN;
    if isfield(EEG, 'epoch') && numel(EEG.epoch) >= tr && isfield(EEG.epoch(tr), 'eventtype')
        et = EEG.epoch(tr).eventtype;
        if iscell(et), vals = et; else, vals = {et}; end
        for i = 1:numel(vals)
            s = char(string(vals{i}));
            tok = regexp(s, 'T(\d\d)_task', 'tokens', 'once');
            if ~isempty(tok), code = str2double(tok{1}); return; end
        end
    end
end
