% debug_csp_diagnosis.m
% 诊断：CSP为什么抓不到C3/C4对侧化？
clear;
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
addpath(eeglab_dir); eeglab nogui;
epoch_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008',...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
EEG_ref = pop_loadset('filename','sub001_epoched_8-30_auto90.set','filepath',epoch_dir);
ch_labels = {EEG_ref.chanlocs.labels};
c3_idx=find(strcmp(ch_labels,'C3')); c4_idx=find(strcmp(ch_labels,'C4'));

fprintf('=== DIAGNOSIS 1: ERD%% at C3/C4 for L vs R MI only, mid window ===\n');
fprintf('%-10s %10s %10s %10s %10s\n','Subject','L_MI_C3','L_MI_C4','R_MI_C3','R_MI_C4');

for si=1:numel(subjects)
    subj=subjects{si};
    EEG=fast_load_set(fullfile(epoch_dir,[subj '_epoched_8-30_auto90.set']));
    
    % Collect MI trials only, mid window (1.0-2.5s)
    L_pow=[]; R_pow=[];
    for tr=1:EEG.trials
        code=epoch_task_code(EEG,tr);
        if isnan(code), continue; end
        pair=mod(code-1,6)+1;
        if pair>2, continue; end  % MI only (pair 1-2)
        hand='L'; if code>6, hand='R'; end
        idx=EEG.times>=1000 & EEG.times<=2500;
        X=squeeze(EEG.data(:,idx,tr));
        Xf=fft_bandpass(X,EEG.srate,8,13);
        bl_idx=EEG.times>=-1000 & EEG.times<=0;
        Xb=squeeze(EEG.data(:,bl_idx,tr));
        Xbf=fft_bandpass(Xb,EEG.srate,8,13);
        p_task=mean(Xf.^2,2); p_base=mean(Xbf.^2,2);
        erd=(p_task./max(p_base,1e-12)-1)*100;
        if strcmp(hand,'L'), L_pow=[L_pow; erd(c3_idx) erd(c4_idx)];
        else, R_pow=[R_pow; erd(c3_idx) erd(c4_idx)]; end
    end
    Lm=mean(L_pow,1); Rm=mean(R_pow,1);
    fprintf('%-10s %+10.1f %+10.1f %+10.1f %+10.1f | C3diff=%.1f C4diff=%.1f\n',...
        subj,Lm(1),Lm(2),Rm(1),Rm(2), Lm(1)-Rm(1), Lm(2)-Rm(2));
end

fprintf('\n=== DIAGNOSIS 2: CSP WITHOUT trace normalization, MI only ===\n');
fprintf('%-10s %8s %8s %8s %8s\n','Subject','CSP1_C3','CSP1_C4','CSP5_C3','CSP5_C4');

lo=8; hi=13; m=3;
for si=1:numel(subjects)
    train_X={}; train_y={};
    for sj=1:numel(subjects)
        if sj==si, continue; end
        EEG=fast_load_set(fullfile(epoch_dir,[subjects{sj} '_epoched_8-30_auto90.set']));
        for tr=1:EEG.trials
            code=epoch_task_code(EEG,tr);
            if isnan(code), continue; end
            pair=mod(code-1,6)+1;
            if pair>2, continue; end  % MI only
            hand='L'; if code>6, hand='R'; end
            idx=EEG.times>=3200 & EEG.times<=3800;
            X=double(EEG.data(:,idx,tr));
            Xf=fft_bandpass(X,EEG.srate,lo,hi);
            train_X{end+1}=Xf; train_y{end+1}=hand;
        end
    end
    C1=zeros(32); n1=0; C2=zeros(32); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2);
        C=X*X';  % NO trace normalization!
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1;
        else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2; R=C1+C2+eye(32)*1e-10;
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    W=[V(:,1:m) V(:,end-m+1:end)]';
    
    fprintf('%-10s %+8.2f %+8.2f %+8.2f %+8.2f\n',subjects{si},...
        W(1,c3_idx),W(1,c4_idx),W(5,c3_idx),W(5,c4_idx));
end

fprintf('\n=== DIAGNOSIS 3: CSP with trace-norm, MI only, EARLY window (0.5-1.5s) ===\n');
fprintf('%-10s %8s %8s %8s %8s\n','Subject','CSP1_C3','CSP1_C4','CSP5_C3','CSP5_C4');

for si=1:numel(subjects)
    train_X={}; train_y={};
    for sj=1:numel(subjects)
        if sj==si, continue; end
        EEG=fast_load_set(fullfile(epoch_dir,[subjects{sj} '_epoched_8-30_auto90.set']));
        for tr=1:EEG.trials
            code=epoch_task_code(EEG,tr);
            if isnan(code), continue; end
            pair=mod(code-1,6)+1;
            if pair>2, continue; end
            hand='L'; if code>6, hand='R'; end
            idx=EEG.times>=500 & EEG.times<=1500;  % EARLY
            X=double(EEG.data(:,idx,tr));
            Xf=fft_bandpass(X,EEG.srate,lo,hi);
            train_X{end+1}=Xf; train_y{end+1}=hand;
        end
    end
    C1=zeros(32); n1=0; C2=zeros(32); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2);
        trc=trace(X*X');
        if trc<1e-30, continue; end
        C=(X*X')/trc;
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1;
        else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2; R=C1+C2+eye(32)*1e-10;
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    W=[V(:,1:m) V(:,end-m+1:end)]';
    
    fprintf('%-10s %+8.2f %+8.2f %+8.2f %+8.2f\n',subjects{si},...
        W(1,c3_idx),W(1,c4_idx),W(5,c3_idx),W(5,c4_idx));
end

fprintf('\nDone.\n');

function EEG = fast_load_set(set_path)
    S=load(set_path,'-mat');
    if isfield(S,'EEG'), EEG=S.EEG; else, EEG=S; end
    if ischar(EEG.data)
        fdt_path=fullfile(fileparts(set_path),char(EEG.data));
        fid=fopen(fdt_path,'rb','ieee-le');
        raw=fread(fid,[EEG.nbchan,EEG.pnts*EEG.trials],'float32=>double');
        fclose(fid);
        EEG.data=reshape(raw,[EEG.nbchan,EEG.pnts,EEG.trials]);
    end
end

function code=epoch_task_code(EEG,tr)
    code=NaN;
    if isfield(EEG,'epoch')&&numel(EEG.epoch)>=tr&&isfield(EEG.epoch(tr),'eventtype')
        et=EEG.epoch(tr).eventtype;
        if iscell(et), vals=et; else, vals={et}; end
        for i=1:numel(vals)
            s=char(string(vals{i}));
            tok=regexp(s,'T(\d\d)_task','tokens','once');
            if ~isempty(tok), code=str2double(tok{1}); return; end
        end
    end
end

function Xf=fft_bandpass(X,fs,lo,hi)
    X=double(X); n=size(X,2);
    if n<4, Xf=X; return; end
    X=X-mean(X,2); F=fft(X,[],2);
    freqs=(0:n-1)*fs/n;
    mask=(freqs>=lo&freqs<=hi)|(freqs>=fs-hi&freqs<=fs-lo);
    F(:,~mask)=0; Xf=real(ifft(F,[],2));
end
