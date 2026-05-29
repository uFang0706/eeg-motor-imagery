% debug_sign_check.m - 检查 CSP filter 原始未归一化的符号
clear;
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
addpath(eeglab_dir);
eeglab nogui;

epoch_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

EEG_ref = pop_loadset('filename', 'sub001_epoched_8-30_auto90.set', 'filepath', epoch_dir);
ch_labels = {EEG_ref.chanlocs.labels};
c3_idx = find(strcmp(ch_labels, 'C3'));
c4_idx = find(strcmp(ch_labels, 'C4'));
n_ch = EEG_ref.nbchan;

t0=3.2; t1=3.8; lo=8; hi=13; m=3;

% Load all
all_data = cell(numel(subjects),1);
for si = 1:numel(subjects)
    subj = subjects{si};
    EEG = fast_load_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    Xs={}; ys={};
    for tr=1:EEG.trials
        code=epoch_task_code(EEG,tr);
        if isnan(code), continue; end
        hand='L'; if code>6, hand='R'; end
        idx=EEG.times>=t0*1000 & EEG.times<=t1*1000;
        X=double(EEG.data(:,idx,tr));
        Xf=fft_bandpass(X,EEG.srate,lo,hi);
        Xs{end+1}=Xf; ys{end+1}=hand;
    end
    all_data{si}={Xs,ys};
end

fprintf('%-10s %8s %8s %8s %8s %8s %8s\n', 'Subject','CSP1_C3','CSP1_C4','CSP5_C3','CSP5_C4','CSP1_C3','CSP1_C4','CSP5_C3','CSP5_C4');
fprintf('%-10s %8s %8s %8s %8s %8s %8s\n', '(no norm)','(raw)','(raw)','(raw)','(raw)','(flipped)','(flipped)','(flipped)','(flipped)');

for si=1:numel(subjects)
    % Train on all except si
    train_X={}; train_y={};
    for sj=1:numel(subjects)
        if sj==si, continue; end
        d=all_data{sj}; train_X=[train_X,d{1}]; train_y=[train_y,d{2}];
    end
    C1=zeros(n_ch); n1=0; C2=zeros(n_ch); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2);
        trc=trace(X*X'); if trc<1e-30, continue; end
        C=(X*X')/trc;
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2;
    R=C1+C2+eye(n_ch)*1e-10;
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    W=[V(:,1:m) V(:,end-m+1:end)]';
    
    % Raw (no normalization)
    w1_raw = W(1,:);
    w5_raw = W(5,:);
    
    % MATLAB-style sign norm
    w1_norm = sign_normalize(w1_raw, c3_idx, c4_idx);
    w5_norm = sign_normalize(w5_raw, c3_idx, c4_idx);
    
    fprintf('%-10s %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f\n', ...
        subjects{si}, ...
        w1_raw(c3_idx), w1_raw(c4_idx), w5_raw(c3_idx), w5_raw(c4_idx), ...
        w1_norm(c3_idx), w1_norm(c4_idx), w5_norm(c3_idx), w5_norm(c4_idx));
end

%% Now plot raw vs normalized for sub001
fprintf('\n=== Plotting sub001 raw vs normalized ===\n');
for si=1
    train_X={}; train_y={};
    for sj=1:numel(subjects)
        if sj==si, continue; end
        d=all_data{sj}; train_X=[train_X,d{1}]; train_y=[train_y,d{2}];
    end
    C1=zeros(n_ch); n1=0; C2=zeros(n_ch); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2);
        trc=trace(X*X'); if trc<1e-30, continue; end
        C=(X*X')/trc;
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2; R=C1+C2+eye(n_ch)*1e-10; Rinv=pinv(R);
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    W=[V(:,1:m) V(:,end-m+1:end)]';
    
    % Raw patterns
    pat_raw = (Rinv*C1*W')' + (Rinv*C2*W')';
    
    % Normalized
    W_norm = W;
    for ki=1:6, W_norm(ki,:)=sign_normalize(W(ki,:),c3_idx,c4_idx); end
    pat_norm = (Rinv*C1*W_norm')' + (Rinv*C2*W_norm')';
    
    % Plot comparison
    figure('Position',[50,50,1400,500],'Color','white');
    cr=10;
    
    subplot(2,4,1);
    topoplot(pat_raw(1,:)',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP1 RAW\nC3=%.2f C4=%.2f',pat_raw(1,c3_idx),pat_raw(1,c4_idx)),'FontSize',10);
    
    subplot(2,4,2);
    topoplot(pat_raw(5,:)',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP5 RAW\nC3=%.2f C4=%.2f',pat_raw(5,c3_idx),pat_raw(5,c4_idx)),'FontSize',10);
    
    subplot(2,4,3);
    topoplot(pat_norm(1,:)',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP1 NORM\nC3=%.2f C4=%.2f',pat_norm(1,c3_idx),pat_norm(1,c4_idx)),'FontSize',10);
    
    subplot(2,4,4);
    topoplot(pat_norm(5,:)',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP5 NORM\nC3=%.2f C4=%.2f',pat_norm(5,c3_idx),pat_norm(5,c4_idx)),'FontSize',10);
    
    % Difference maps (L-R)
    subplot(2,4,5);
    diff_raw = pat_raw(1,:) - pat_raw(5,:);
    topoplot(diff_raw',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP1−CSP5 RAW\nC3-C4 contrast'),'FontSize',10);
    
    subplot(2,4,6);
    diff_norm = pat_norm(1,:) - pat_norm(5,:);
    topoplot(diff_norm',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP1−CSP5 NORM\nC3-C4 contrast'),'FontSize',10);
    
    % Also try: reverse CSP5 sign manually
    subplot(2,4,7);
    topoplot(-pat_raw(5,:)',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP5 RAW × −1\nC3=%.2f C4=%.2f',-pat_raw(5,c3_idx),-pat_raw(5,c4_idx)),'FontSize',10);
    
    subplot(2,4,8);
    topoplot(-pat_norm(5,:)',EEG_ref.chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('CSP5 NORM × −1\nC3=%.2f C4=%.2f',-pat_norm(5,c3_idx),-pat_norm(5,c4_idx)),'FontSize',10);
    
    colormap('jet');
    sgtitle(sprintf('%s: CSP Pattern Sign Debug',subjects{si}),'FontSize',13,'FontWeight','bold');
    exportgraphics(gcf,'/Users/yuwan/.openclaw/workspace/temp/csp_sign_debug.png','Resolution',150);
    close(gcf);
    fprintf('Saved debug figure\n');
end

function w = sign_normalize(w, c3_idx, c4_idx)
    if sign(w(c3_idx))*sign(w(c4_idx)) < 0 && abs(w(c3_idx)) > abs(w(c4_idx))
        w = -w;
    elseif sign(w(c3_idx))*sign(w(c4_idx)) < 0 && abs(w(c4_idx)) > abs(w(c3_idx))
        w = -w;
    elseif sign(w(c3_idx)) < 0 && abs(w(c3_idx)) > abs(w(c4_idx))
        w = -w;
    elseif sign(w(c4_idx)) < 0 && abs(w(c4_idx)) > abs(w(c3_idx))
        w = -w;
    end
    if mean(w) < 0, w = -w; end
end

function EEG = fast_load_set(set_path)
    S = load(set_path, '-mat');
    if isfield(S, 'EEG'), EEG = S.EEG; else, EEG = S; end
    if ischar(EEG.data)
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

function Xf = fft_bandpass(X, fs, lo, hi)
    X=double(X); n=size(X,2);
    if n<4, Xf=X; return; end
    X=X-mean(X,2); F=fft(X,[],2);
    freqs=(0:n-1)*fs/n;
    mask=(freqs>=lo&freqs<=hi)|(freqs>=fs-hi&freqs<=fs-lo);
    F(:,~mask)=0; Xf=real(ifft(F,[],2));
end
