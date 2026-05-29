% csp_mi_fullwindow.m - MI only, 0-3.8s, 8-13Hz, m=3
eeglab_dir='/Users/yuwan/Documents/MATLAB/eeglab'; addpath(eeglab_dir); eeglab nogui;
epoch_dir='/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
subjects={'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
EEG_ref=pop_loadset('filename','sub001_epoched_8-30_auto90.set','filepath',epoch_dir);
chanlocs=EEG_ref.chanlocs; ch_labels={chanlocs.labels};
c3=find(strcmp(ch_labels,'C3')); c4=find(strcmp(ch_labels,'C4'));
out='/Users/yuwan/.openclaw/workspace/temp/csp_mi_fullwindow';
if ~exist(out,'dir'), mkdir(out); end

fprintf('LEFT vs RIGHT, MI only, 0-3.8s, 8-13Hz, m=3\n');
fprintf('%-10s %8s %8s %8s %8s\n','Subject','CSP1_C3','CSP1_C4','CSP5_C3','CSP5_C4');

for si=1:numel(subjects)
    train_X={}; train_y={};
    for sj=1:numel(subjects)
        if sj==si, continue; end
        EEG=fast_load_set(fullfile(epoch_dir,[subjects{sj} '_epoched_8-30_auto90.set']));
        for tr=1:EEG.trials
            code=epoch_task_code(EEG,tr); if isnan(code), continue; end
            pair=mod(code-1,6)+1; if pair>2, continue; end  % MI only
            hand='L'; if code>6, hand='R'; end
            idx=EEG.times>=0 & EEG.times<=3800;
            X=double(EEG.data(:,idx,tr)); Xf=fft_bandpass(X,EEG.srate,8,13);
            train_X{end+1}=Xf; train_y{end+1}=hand;
        end
    end
    nL=sum(strcmp(train_y,'L')); nR=sum(strcmp(train_y,'R'));
    
    C1=zeros(32); n1=0; C2=zeros(32); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2); trc=trace(X*X');
        if trc<1e-30, continue; end
        C=(X*X')/trc;
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2; R=C1+C2+eye(32)*1e-10;
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    W=[V(:,1:3) V(:,end-2:end)]';
    Rinv=pinv(R); pat=(Rinv*C1*W')'+(Rinv*C2*W')';
    
    fprintf('%-10s %+8.2f %+8.2f %+8.2f %+8.2f  (nL=%d nR=%d)\n',...
        subjects{si},W(1,c3),W(1,c4),W(5,c3),W(5,c4),nL,nR);
    
    cr=max(max(abs(pat(1,:))),max(abs(pat(5,:))))*1.1; if cr<0.5, cr=2; end
    fig=figure('Position',[50,50,1000,480],'Color','white','Visible','off');
    subplot(1,2,1); topoplot(pat(1,:)',chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('%s Left (CSP1)',subjects{si}),'FontSize',13,'FontWeight','bold');
    subplot(1,2,2); topoplot(pat(5,:)',chanlocs,'maplimits',[-cr,cr],'electrodes','on');
    title(sprintf('%s Right (CSP5)',subjects{si}),'FontSize',13,'FontWeight','bold');
    sgtitle(sprintf('%s  MI only, 0-3.8s, 8-13Hz',subjects{si}),'FontSize',12);
    colormap('jet'); colorbar('Position',[0.92,0.15,0.02,0.7]);
    exportgraphics(fig,fullfile(out,sprintf('%s_csp_mi_full.png',subjects{si})),'Resolution',150);
    close(fig);
end
fprintf('Done: %s\n',out);

function EEG=fast_load_set(p)
    S=load(p,'-mat'); if isfield(S,'EEG'), EEG=S.EEG; else, EEG=S; end
    if ischar(EEG.data)
        fp=fullfile(fileparts(p),char(EEG.data)); fid=fopen(fp,'rb','ieee-le');
        raw=fread(fid,[EEG.nbchan,EEG.pnts*EEG.trials],'float32=>double'); fclose(fid);
        EEG.data=reshape(raw,[EEG.nbchan,EEG.pnts,EEG.trials]);
    end
end

function code=epoch_task_code(EEG,tr)
    code=NaN;
    if isfield(EEG,'epoch')&&numel(EEG.epoch)>=tr&&isfield(EEG.epoch(tr),'eventtype')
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
