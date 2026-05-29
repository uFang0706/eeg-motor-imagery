% csp_all_subjects_one_figure.m
% 13 subjects, 2 CSP topomaps each, all in one figure
eeglab_dir='/Users/yuwan/Documents/MATLAB/eeglab'; addpath(eeglab_dir); eeglab nogui;
epoch_dir='/Users/yuwan/code/eeg/derivatives/eeglab/05_epoched';
subjects={'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
EEG_ref=pop_loadset('filename','sub001_epoched_8-30_auto90.set','filepath',epoch_dir);
chanlocs=EEG_ref.chanlocs; ch_labels={chanlocs.labels};
c3=find(strcmp(ch_labels,'C3')); c4=find(strcmp(ch_labels,'C4'));
n_subj=numel(subjects); n_ch=32;

fprintf('Computing MI-only, 0-3.8s, 8-13Hz CSP for all subjects...\n');
all_pats=zeros(n_subj,2,n_ch);  % (subj, comp, ch)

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
    C1=zeros(n_ch); n1=0; C2=zeros(n_ch); n2=0;
    for i=1:numel(train_X)
        X=train_X{i}-mean(train_X{i},2); trc=trace(X*X');
        if trc<1e-30, continue; end
        C=(X*X')/trc;
        if strcmp(train_y{i},'L'), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/n1; C2=C2/n2; R=C1+C2+eye(n_ch)*1e-10;
    [V,D]=eig(C1,R); [~,ord]=sort(real(diag(D)),'descend'); V=V(:,ord);
    Rinv=pinv(R); W=[V(:,1:3) V(:,end-2:end)]';
    pat=(Rinv*C1*W')'+(Rinv*C2*W')';
    all_pats(si,1,:)=pat(1,:); all_pats(si,2,:)=pat(5,:);
    fprintf('  %s: CSP1 C3=%.2f C4=%.2f | CSP5 C3=%.2f C4=%.2f\n',...
        subjects{si},pat(1,c3),pat(1,c4),pat(5,c3),pat(5,c4));
end

%% Draw one big figure
fprintf('Drawing...\n');
all_vals=all_pats(:);
crange=prctile(abs(all_vals),95)*1.1;

fig=figure('Position',[20,20,600,2800],'Color','white');

for si=1:n_subj
    patL=squeeze(all_pats(si,1,:));
    patR=squeeze(all_pats(si,2,:));
    
    subplot(n_subj,2,(si-1)*2+1);
    topoplot(patL,chanlocs,'maplimits',[-crange,crange],'electrodes','off');
    if si==1, title(sprintf('Left Hand\nCSP1'),'FontSize',10,'FontWeight','bold'); end
    text(-1.05,0,subjects{si},'FontSize',9,'FontWeight','bold','HorizontalAlignment','right');
    
    subplot(n_subj,2,(si-1)*2+2);
    topoplot(patR,chanlocs,'maplimits',[-crange,crange],'electrodes','off');
    if si==1, title(sprintf('Right Hand\nCSP5'),'FontSize',10,'FontWeight','bold'); end
end

colormap('jet');
sgtitle('CSP Spatial Patterns — Left vs Right Hand (MI only, 0–3.8 s, 8–13 Hz, LOSO)',...
    'FontSize',13,'FontWeight','bold');
c=colorbar('Position',[0.93,0.08,0.015,0.84]);
ylabel(c,'Pattern Weight','FontSize',10);

out='/Users/yuwan/.openclaw/workspace/temp/csp_all_13_one_fig.png';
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
