% Deeper EEG probe: channel labels, sliding-window ERD/ERS, CSP baselines - Auto80 sensitivity.
clear; clc;
project_dir = '/Users/yuwan/code/eeg';
eeglab_dir = '/Users/yuwan/Documents/MATLAB/eeglab';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
log_dir = fullfile(out_root, 'logs');
deep_dir = fullfile(log_dir, 'deeper_probe_auto80');
if ~exist(deep_dir, 'dir'), mkdir(deep_dir); end
subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008','sub011','sub012','sub013','sub015','sub06','sub08'};
condition_names = {'L_MI_Open','L_MI_Close','L_VMI_Open','L_VMI_Close','L_REAL_Open','L_REAL_Close', ...
                   'R_MI_Open','R_MI_Close','R_VMI_Open','R_VMI_Close','R_REAL_Open','R_REAL_Close'};
addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

% 1) Channel labels from first subject
EEG = pop_loadset('filename', [subjects{1} '_epoched_8-30_auto80.set'], 'filepath', epoch_dir);
labels = {EEG.chanlocs.labels};
fid = fopen(fullfile(deep_dir, 'channel_labels.csv'), 'w');
fprintf(fid, 'index,label,X,Y,Z,theta,radius\n');
for i=1:numel(labels)
    X=nan;Y=nan;Z=nan;theta=nan;radius=nan;
    if isfield(EEG.chanlocs,'X'), X=EEG.chanlocs(i).X; end
    if isfield(EEG.chanlocs,'Y'), Y=EEG.chanlocs(i).Y; end
    if isfield(EEG.chanlocs,'Z'), Z=EEG.chanlocs(i).Z; end
    if isfield(EEG.chanlocs,'theta'), theta=EEG.chanlocs(i).theta; end
    if isfield(EEG.chanlocs,'radius'), radius=EEG.chanlocs(i).radius; end
    fprintf(fid, '%d,"%s",%.10g,%.10g,%.10g,%.10g,%.10g\n', i, labels{i}, X,Y,Z,theta,radius);
end
fclose(fid);

% 2) Sliding-window ERD/ERS for C3/C4/Cz
channels_interest = {'C3','C4','Cz'};
bands = {'mu',8,13; 'beta',13,30; 'total',8,30};
win_sec = 0.5; step_sec = 0.1;
time_centers = -0.75:step_sec:3.75; % 500ms windows inside -1..4
fid = fopen(fullfile(deep_dir, 'sliding_erd_trials.csv'), 'w');
fprintf(fid, 'subject,trial,condition_code,condition,hand,mode,action,channel,band,time_center,log_ratio\n');
for s=1:numel(subjects)
    subj=subjects{s}; fprintf('Sliding ERD %s\n', subj);
    EEG = pop_loadset('filename', [subj '_epoched_8-30_auto80.set'], 'filepath', epoch_dir);
    EEG = eeg_checkset(EEG);
    labels = {EEG.chanlocs.labels};
    base_idx = find(EEG.times >= -1000 & EEG.times < 0);
    for tr=1:EEG.trials
        code = epoch_task_code(EEG,tr);
        if isnan(code) || code < 1 || code > 12
            code_str='NA'; cond='UNKNOWN'; hand=''; mode=''; action='';
        else
            code_str=sprintf('T%02d',code); cond=condition_names{code}; [hand,mode,action]=condition_factors(code);
        end
        for c=1:numel(channels_interest)
            ci=find(strcmpi(labels, channels_interest{c}),1); if isempty(ci), continue; end
            xb=double(squeeze(EEG.data(ci,base_idx,tr)));
            for b=1:size(bands,1)
                base_p = fft_bandpower(xb, EEG.srate, bands{b,2}, bands{b,3});
                for tc=time_centers
                    t0=(tc-win_sec/2)*1000; t1=(tc+win_sec/2)*1000;
                    idx=find(EEG.times >= t0 & EEG.times < t1);
                    if isempty(idx), continue; end
                    xw=double(squeeze(EEG.data(ci,idx,tr)));
                    task_p=fft_bandpower(xw, EEG.srate, bands{b,2}, bands{b,3});
                    lr=log((task_p+eps)/(base_p+eps));
                    fprintf(fid, '"%s",%d,"%s","%s","%s","%s","%s","%s","%s",%.2f,%.10g\n', subj,tr,code_str,cond,hand,mode,action,labels{ci},bands{b,1},tc,lr);
                end
            end
        end
    end
end
fclose(fid);

% aggregate sliding means by factors
T = readtable(fullfile(deep_dir, 'sliding_erd_trials.csv'), 'TextType','string');
[G, condG, handG, modeG, actionG, chanG, bandG, timeG] = findgroups(T.condition, T.hand, T.mode, T.action, T.channel, T.band, T.time_center);
Agg = table(condG, handG, modeG, actionG, chanG, bandG, timeG, 'VariableNames', {'condition','hand','mode','action','channel','band','time_center'});
Agg.n = splitapply(@numel, T.log_ratio, G);
Agg.mean_log_ratio = splitapply(@mean, T.log_ratio, G);
Agg.median_log_ratio = splitapply(@median, T.log_ratio, G);
Agg.pct_erd = splitapply(@(x) mean(x<0), T.log_ratio, G);
writetable(Agg, fullfile(deep_dir, 'sliding_erd_by_condition.csv'));
[G, modeG, chanG, bandG, timeG] = findgroups(T.mode, T.channel, T.band, T.time_center);
Agg2 = table(modeG, chanG, bandG, timeG, 'VariableNames', {'mode','channel','band','time_center'});
Agg2.n = splitapply(@numel, T.log_ratio, G);
Agg2.mean_log_ratio = splitapply(@mean, T.log_ratio, G);
Agg2.median_log_ratio = splitapply(@median, T.log_ratio, G);
Agg2.pct_erd = splitapply(@(x) mean(x<0), T.log_ratio, G);
writetable(Agg2, fullfile(deep_dir, 'sliding_erd_by_mode.csv'));

% 3) All-channel CSP baseline, using 8-30 epoched data.
cls_tasks = {'Left_vs_Right','Open_vs_Close','MI_vs_VMI','MI_vs_REAL','VMI_vs_REAL'};
fid = fopen(fullfile(deep_dir, 'csp_loso_results.csv'), 'w');
fprintf(fid, 'task,n_trials,subjects,labels,n_components,accuracy,balanced_accuracy\n');
for ti=1:numel(cls_tasks)
    task=cls_tasks{ti};
    [acc,bacc,ntr,nsub,labstr] = run_csp_task(subjects, epoch_dir, condition_names, task, 3);
    fprintf(fid, '"%s",%d,%d,"%s",%d,%.10g,%.10g\n', task,ntr,nsub,labstr,3,acc,bacc);
    fprintf('CSP %s acc %.3f bacc %.3f\n', task, acc, bacc);
end
fclose(fid);
fprintf('Deep probe outputs written to %s\n', deep_dir);

function [hand, mode, action] = condition_factors(code)
    if code <= 6, hand = 'L'; else, hand = 'R'; end
    pair = mod(code-1, 6) + 1;
    if pair <= 2, mode = 'MI'; elseif pair <= 4, mode = 'VMI'; else, mode = 'REAL'; end
    if mod(code,2)==1, action='Open'; else, action='Close'; end
end
function code = epoch_task_code(EEG, tr)
    code = NaN;
    if isfield(EEG,'epoch') && numel(EEG.epoch)>=tr && isfield(EEG.epoch(tr),'eventtype')
        et=EEG.epoch(tr).eventtype; if ~iscell(et), et={et}; end
        for i=1:numel(et)
            t=et{i}; if isstring(t), t=char(t); end
            if ischar(t)
                tok=regexp(strtrim(t),'^T(\d{2})_task$','tokens','once');
                if ~isempty(tok), code=str2double(tok{1}); return; end
            end
        end
    end
end
function p = fft_bandpower(x, fs, lo, hi)
    x=x(:); x=x-mean(x); n=numel(x);
    if n < 4, p=NaN; return; end
    win=0.5-0.5*cos(2*pi*(0:n-1)'/(n-1)); xw=x.*win;
    X=fft(xw); P2=(abs(X).^2)/(fs*sum(win.^2));
    if mod(n,2)==0, P1=P2(1:n/2+1); P1(2:end-1)=2*P1(2:end-1);
    else, P1=P2(1:(n+1)/2); P1(2:end)=2*P1(2:end); end
    f=(0:numel(P1)-1)'*fs/n; idx=f>=lo & f<hi;
    if any(idx), p=mean(P1(idx)); else, p=NaN; end
end
function [acc,bacc,ntr,nsub,labstr] = run_csp_task(subjects, epoch_dir, condition_names, task, m)
    Xs={}; ys={}; ss={};
    for s=1:numel(subjects)
        subj=subjects{s}; EEG=pop_loadset('filename',[subj '_epoched_8-30_auto80.set'],'filepath',epoch_dir); EEG=eeg_checkset(EEG);
        for tr=1:EEG.trials
            code=epoch_task_code(EEG,tr); if isnan(code), continue; end
            [hand,mode,action]=condition_factors(code);
            [keep,label]=task_label(task,hand,mode,action); if ~keep, continue; end
            dat=double(squeeze(EEG.data(:,:,tr))); % chan x time
            Xs{end+1}=dat; ys{end+1}=label; ss{end+1}=subj; %#ok<AGROW>
        end
    end
    labels=unique(ys); labstr=strjoin(labels,'/'); ntr=numel(ys); nsub=numel(unique(ss));
    pred={}; truey={};
    for si=1:numel(subjects)
        test_subj=subjects{si}; train_idx=find(~strcmp(ss,test_subj)); test_idx=find(strcmp(ss,test_subj));
        if isempty(train_idx) || isempty(test_idx), continue; end
        W = csp_filters(Xs(train_idx), ys(train_idx), labels, m);
        Ftrain = csp_features(Xs(train_idx), W); Ftest = csp_features(Xs(test_idx), W);
        % z-score by train
        mu=mean(Ftrain,1); sd=std(Ftrain,0,1); sd(sd==0)=1;
        Ftrain=(Ftrain-mu)./sd; Ftest=(Ftest-mu)./sd;
        cent=zeros(numel(labels), size(Ftrain,2));
        for li=1:numel(labels), cent(li,:)=mean(Ftrain(strcmp(ys(train_idx),labels{li}),:),1); end
        for k=1:numel(test_idx)
            d=sum((cent - Ftest(k,:)).^2,2); [~,bi]=min(d);
            pred{end+1}=labels{bi}; truey{end+1}=ys{test_idx(k)}; %#ok<AGROW>
        end
    end
    acc=mean(strcmp(pred,truey)); ba=[];
    for li=1:numel(labels)
        idx=strcmp(truey,labels{li}); ba(end+1)=mean(strcmp(pred(idx), truey(idx))); %#ok<AGROW>
    end
    bacc=mean(ba);
end
function [keep,label]=task_label(task,hand,mode,action)
    keep=false; label='';
    switch task
        case 'Left_vs_Right', keep=true; label=hand;
        case 'Open_vs_Close', keep=true; label=action;
        case 'MI_vs_VMI', keep=strcmp(mode,'MI')||strcmp(mode,'VMI'); label=mode;
        case 'MI_vs_REAL', keep=strcmp(mode,'MI')||strcmp(mode,'REAL'); label=mode;
        case 'VMI_vs_REAL', keep=strcmp(mode,'VMI')||strcmp(mode,'REAL'); label=mode;
    end
end
function W = csp_filters(Xs, ys, labels, m)
    C1=0; C2=0; n1=0; n2=0;
    for i=1:numel(Xs)
        X=Xs{i}; X=X-mean(X,2); C=(X*X')/(trace(X*X')+eps);
        if strcmp(ys{i}, labels{1}), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/max(n1,1); C2=C2/max(n2,1);
    [V,D]=eig(C1, C1+C2); [~,ord]=sort(diag(D),'descend'); V=V(:,ord);
    W=[V(:,1:m) V(:,end-m+1:end)]';
end
function F = csp_features(Xs, W)
    F=zeros(numel(Xs), size(W,1));
    for i=1:numel(Xs)
        Z=W*(Xs{i}-mean(Xs{i},2)); v=var(Z,0,2); F(i,:)=log((v/sum(v)+eps))';
    end
end
