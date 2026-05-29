% csp_all_one_figure_v2.m - 带符号归一化 + 稳健 forward model
eeglab_dir='/Users/yuwan/Documents/MATLAB/eeglab'; addpath(eeglab_dir); eeglab nogui;
epoch_dir='/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
subjects={'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
EEG_ref=pop_loadset('filename','sub001_epoched_8-30_auto90.set','filepath',epoch_dir);
chanlocs=EEG_ref.chanlocs; ch_labels={chanlocs.labels};
c3=find(strcmp(ch_labels,'C3')); c4=find(strcmp(ch_labels,'C4'));
n_subj=numel(subjects); n_ch=32;

fprintf('MI-only, 0-3.8s, 8-13Hz, m=3, sign-normalized forward model\n');
all_pats=zeros(n_subj,2,n_ch);
all_c3c4=zeros(n_subj,4);  % CSP1_C3, CSP1_C4, CSP5_C3, CSP5_C4

for si=1:n_subj
    train_X={}; train_y={};
    for sj=1:n_subj
        if sj==si, continue; end
        EEG=fast_load_set(fullfile(epoch_dir,[subjects{sj} '_epoched_8-30_auto90.set']));
        for tr=1:EEG.trials
            code=epoch_task_code(EEG,tr); if isnan(code), continue; end
            pair=mod(code-1,6)+1; if pair>2, continue; end
            hand='L'; if code>6, hand='R'; end
            idx=EEG.times>=0 & EEG.times<=3800;
            X=double(EEG.data(:,idx,tr)); Xf=fft_bandpass(X,EEG.srate,8,13);
            train_X{end+1}=Xf; train_y{end+1}=hand;
        end
    end
    nL=sum(strcmp(train_y,'L')); nR=sum(strcmp(train_y,'R'));
    
    C1=zeros(n_ch); n1=0; C2=zeros(n_ch); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2); trc=trace(X*X');
        if trc<1e-30, continue; end
        C=(X*X')/trc;
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2;
    R=C1+C2+eye(n_ch)*1e-8;  % stronger regularization
    
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    W=[V(:,1:3) V(:,end-2:end)]';  % (6,32)
    
    % === SIGN NORMALIZATION for CSP filters ===
    % CSP1: force C4 positive (right motor → left hand)
    % CSP5: force C3 positive (left motor → right hand)
    w1=W(1,:); w5=W(5,:);
    if w1(c4) < 0, w1=-w1; end
    if w5(c3) < 0, w5=-w5; end
    
    % Use filter weights directly as scalp patterns (no unstable R^-1)
    all_pats(si,1,:)=w1;
    all_pats(si,2,:)=w5;
    all_c3c4(si,:)=[w1(c3) w1(c4) w5(c3) w5(c4)];
    fprintf('  %s: CSP1 C3=%+.2f C4=%+.2f | CSP5 C3=%+.2f C4=%+.2f | n=%dL/%dR\n',...
        subjects{si},w1(c3),w1(c4),w5(c3),w5(c4),nL,nR);
end

%% Verify: CSP5 should have C3 positive, C4 negative (or at least C3 > C4)
n_contra=sum(all_c3c4(:,3)>0 & all_c3c4(:,4)<0);
n_consist=sum(all_c3c4(:,3) > all_c3c4(:,4));
fprintf('\nCSP5 contralateral (C3+ C4-): %d/13\n', n_contra);
fprintf('CSP5 C3 > C4: %d/13\n', n_consist);

%% Draw
fprintf('Drawing...\n');
all_vals=all_pats(:);
crange=prctile(abs(all_vals),95)*1.1;

fig=figure('Position',[20,20,600,2800],'Color','white');
for si=1:n_subj
    patL=squeeze(all_pats(si,1,:));
    patR=squeeze(all_pats(si,2,:));
    
    subplot(n_subj,2,(si-1)*2+1);
    topoplot(patL,chanlocs,'maplimits',[-crange,crange],'electrodes','off');
    if si==1, title('Left Hand  CSP1','FontSize',10,'FontWeight','bold'); end
    ylabel(subjects{si},'FontSize',9,'FontWeight','bold');
    
    subplot(n_subj,2,(si-1)*2+2);
    topoplot(patR,chanlocs,'maplimits',[-crange,crange],'electrodes','off');
    if si==1, title('Right Hand  CSP5','FontSize',10,'FontWeight','bold'); end
end

colormap('jet');
sgtitle({'CSP Forward Model Patterns — Left vs Right Hand',...
    'MI only, 0–3.8 s, 8–13 Hz, m=3, LOSO, sign-normalized'},...
    'FontSize',12,'FontWeight','bold');
c=colorbar('Position',[0.93,0.08,0.015,0.84]);
ylabel(c,'Pattern Weight','FontSize',10);

out='/Users/yuwan/.openclaw/workspace/temp/csp_all_13_v2.png';
exportgraphics(fig,out,'Resolution',200);
close(fig);
fprintf('Saved: %s\n',out);

function EEG=fast_load_set(p)
    S=load(p,'-mat'); if isfield(S,'EEG'), EEG=S.EEG; else, EEG=S; end
    if ischar(EEG.data)
        fp=fullfile(fileparts(p),char(EEG.data)); fid=fopen(fp,'rb','ieee-le');
        raw=fread(fid,[EEG.nbchan,EEG.pnts*EEG.trials],'float32=>double'); fclose(fid);
        EEG.data=reshape(raw,[EEG.nbchan,EEG.pnts,EEG.trials]);
    end
end
function code=epoch_task_code(EEG,tr)
    code=NaN; if isfield(EEG,'epoch')&&numel(EEG.epoch)>=tr&&isfield(EEG.epoch(tr),'eventtype')
        et=EEG.epoch(tr).eventtype; if iscell(et), vals=et; else, vals={et}; end
        for i=1:numel(vals), s=char(string(vals{i}));
            tok=regexp(s,'T(\d\d)_task','tokens','once');
            if ~isempty(tok), code=str2double(tok{1}); return; end
        end
    end
end
function Xf=fft_bandpass(X,fs,lo,hi)
    X=double(X); n=size(X,2); if n<4, Xf=X; return; end
    X=X-mean(X,2); F=fft(X,[],2); freqs=(0:n-1)*fs/n;
    mask=(freqs>=lo&freqs<=hi)|(freqs>=fs-hi&freqs<=fs-lo);
    F(:,~mask)=0; Xf=real(ifft(F,[],2));
end
