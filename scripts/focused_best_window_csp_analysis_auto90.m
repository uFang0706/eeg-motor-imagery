% Focused analysis for the best Auto90 windowed CSP findings.
% Pure MATLAB: manually load .set/.fdt, no EEGLAB startup.
% Outputs per-subject LOSO predictions, sensitivity by complete-subject subset,
% confusion matrices, and classifier/m comparisons.

clear; clc;
project_dir = '/Users/yuwan/code/eeg';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
out_dir = fullfile(out_root, 'logs', 'windowed_fbcsp_auto90', 'focused_best_models');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
complete_subjects = {'sub001','sub002','sub007','sub013','sub015','sub06','sub08'};

configs = {
    'MI_vs_VMI_early_total','MI_vs_VMI','early_vmi',0.0,0.8,'total',8,30;
    'MI_vs_VMI_early_mu','MI_vs_VMI','early_vmi',0.0,0.8,'mu',8,13;
    'MI_vs_VMI_late_total','MI_vs_VMI','late_rebound',3.2,3.8,'total',8,30;
    'VMI_vs_REAL_early_total','VMI_vs_REAL','early_vmi',0.0,0.8,'total',8,30;
    'VMI_vs_REAL_late_total','VMI_vs_REAL','late_rebound',3.2,3.8,'total',8,30;
    'Left_vs_Right_late_mu','Left_vs_Right','late_rebound',3.2,3.8,'mu',8,13;
    'MI_vs_REAL_late_total','MI_vs_REAL','late_rebound',3.2,3.8,'total',8,30;
};
ms = [2 3 4];
classifiers = {'centroid','diaglda','reglda'};

fprintf('Loading trials...\n');
Trials = struct('subject',{},'code',{},'hand',{},'mode',{},'action',{},'data',{},'times',{},'srate',{});
for s=1:numel(subjects)
    subj = subjects{s}; fprintf('  %s\n', subj);
    EEG = fast_load_epoched_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    for tr=1:EEG.trials
        code = epoch_task_code(EEG,tr); if isnan(code), continue; end
        [hand,mode,action] = condition_factors(code);
        rec.subject = subj; rec.code = code; rec.hand = hand; rec.mode = mode; rec.action = action;
        rec.data = double(squeeze(EEG.data(:,:,tr))); rec.times = double(EEG.times); rec.srate = EEG.srate;
        Trials(end+1) = rec; %#ok<SAGROW>
    end
end
fprintf('Loaded %d trials.\n', numel(Trials));

summary_path = fullfile(out_dir, 'model_comparison_summary.csv');
pred_path = fullfile(out_dir, 'trial_predictions.csv');
subj_path = fullfile(out_dir, 'per_subject_accuracy.csv');
conf_path = fullfile(out_dir, 'confusion_matrices.csv');

sfid = fopen(summary_path, 'w');
fprintf(sfid, 'config,task,window,band,t0,t1,m,classifier,subset,n_trials,subjects,labels,accuracy,balanced_accuracy\n');
pfid = fopen(pred_path, 'w');
fprintf(pfid, 'config,m,classifier,subset,test_subject,true_label,pred_label\n');
subfid = fopen(subj_path, 'w');
fprintf(subfid, 'config,m,classifier,subset,subject,n_trials,accuracy,balanced_accuracy\n');
cfid = fopen(conf_path, 'w');
fprintf(cfid, 'config,m,classifier,subset,true_label,pred_label,count\n');

for ci=1:size(configs,1)
    cfg.name = configs{ci,1}; cfg.task = configs{ci,2}; cfg.window = configs{ci,3};
    cfg.t0 = configs{ci,4}; cfg.t1 = configs{ci,5}; cfg.band = configs{ci,6}; cfg.lo = configs{ci,7}; cfg.hi = configs{ci,8};
    for mi=1:numel(ms)
        m = ms(mi);
        for cl=1:numel(classifiers)
            clf = classifiers{cl};
            for subset_i=1:2
                if subset_i == 1
                    subset_name = 'all13'; subset_subjects = subjects;
                else
                    subset_name = 'complete7'; subset_subjects = complete_subjects;
                end
                [pred,truey,testsubj,labels,ntr,nsub] = run_loso_config(Trials, subset_subjects, cfg, m, clf);
                [acc,bacc] = metrics(pred,truey,labels);
                fprintf(sfid, '"%s","%s","%s","%s",%.3f,%.3f,%d,"%s","%s",%d,%d,"%s",%.10g,%.10g\n', ...
                    cfg.name,cfg.task,cfg.window,cfg.band,cfg.t0,cfg.t1,m,clf,subset_name,ntr,nsub,strjoin(labels,'/'),acc,bacc);
                fprintf('%s m%d %s %s bacc %.3f acc %.3f n=%d\n', cfg.name,m,clf,subset_name,bacc,acc,ntr);
                for k=1:numel(pred)
                    fprintf(pfid, '"%s",%d,"%s","%s","%s","%s","%s"\n', cfg.name,m,clf,subset_name,testsubj{k},truey{k},pred{k});
                end
                for si=1:numel(subset_subjects)
                    subj = subset_subjects{si}; idx = strcmp(testsubj,subj);
                    if any(idx)
                        [sacc,sbacc] = metrics(pred(idx),truey(idx),labels);
                        fprintf(subfid, '"%s",%d,"%s","%s","%s",%d,%.10g,%.10g\n', cfg.name,m,clf,subset_name,subj,sum(idx),sacc,sbacc);
                    end
                end
                for li=1:numel(labels)
                    for lj=1:numel(labels)
                        cnt = sum(strcmp(truey,labels{li}) & strcmp(pred,labels{lj}));
                        fprintf(cfid, '"%s",%d,"%s","%s","%s","%s",%d\n', cfg.name,m,clf,subset_name,labels{li},labels{lj},cnt);
                    end
                end
            end
        end
    end
end
fclose(sfid); fclose(pfid); fclose(subfid); fclose(cfid);
fprintf('Focused analysis outputs written to %s\n', out_dir);

function [pred,truey,testsubj,labels,ntr,nsub] = run_loso_config(Trials, subjects, cfg, m, clf)
    recs = {}; ys = {}; ss = {};
    for i=1:numel(Trials)
        if ~any(strcmp(subjects, Trials(i).subject)), continue; end
        [keep,label] = task_label(cfg.task, Trials(i).hand, Trials(i).mode, Trials(i).action);
        if ~keep, continue; end
        recs{end+1} = Trials(i); ys{end+1} = label; ss{end+1} = Trials(i).subject; %#ok<AGROW>
    end
    labels = unique(ys); ntr = numel(ys); nsub = numel(unique(ss));
    pred = {}; truey = {}; testsubj = {};
    for si=1:numel(subjects)
        subj = subjects{si}; train_idx=find(~strcmp(ss,subj)); test_idx=find(strcmp(ss,subj));
        if isempty(train_idx) || isempty(test_idx), continue; end
        Xtrain = make_Xs(recs(train_idx), cfg); Xtest = make_Xs(recs(test_idx), cfg);
        W = csp_filters(Xtrain, ys(train_idx), labels, m);
        Ftrain = csp_features(Xtrain, W); Ftest = csp_features(Xtest, W);
        [Ftrain,Ftest] = zscore_train_test(Ftrain,Ftest);
        p = classify_features(Ftrain, ys(train_idx), Ftest, labels, clf);
        for k=1:numel(p)
            pred{end+1} = p{k}; truey{end+1} = ys{test_idx(k)}; testsubj{end+1}=subj; %#ok<AGROW>
        end
    end
end
function Xs = make_Xs(recs, cfg)
    Xs = cell(1,numel(recs));
    for i=1:numel(recs)
        r = recs{i}; idx = r.times >= cfg.t0*1000 & r.times <= cfg.t1*1000;
        X = r.data(:,idx); Xs{i} = fft_bandpass_segment(X, r.srate, cfg.lo, cfg.hi);
    end
end
function pred = classify_features(Ftrain, ytrain, Ftest, labels, clf)
    switch clf
        case 'centroid'
            cent=zeros(numel(labels), size(Ftrain,2));
            for li=1:numel(labels), cent(li,:)=mean(Ftrain(strcmp(ytrain,labels{li}),:),1); end
            pred = cell(1,size(Ftest,1));
            for k=1:size(Ftest,1), d=sum((cent-Ftest(k,:)).^2,2); [~,bi]=min(d); pred{k}=labels{bi}; end
        case 'diaglda'
            pred = lda_predict(Ftrain,ytrain,Ftest,labels,'diag');
        case 'reglda'
            pred = lda_predict(Ftrain,ytrain,Ftest,labels,'reg');
        otherwise
            error('Unknown classifier %s', clf);
    end
end
function pred = lda_predict(Ftrain,ytrain,Ftest,labels,mode)
    d = size(Ftrain,2); means=zeros(numel(labels),d); pri=zeros(numel(labels),1);
    for li=1:numel(labels)
        idx=strcmp(ytrain,labels{li}); means(li,:)=mean(Ftrain(idx,:),1); pri(li)=mean(idx);
    end
    Xc=[];
    for li=1:numel(labels)
        idx=strcmp(ytrain,labels{li}); Xc=[Xc; Ftrain(idx,:)-means(li,:)]; %#ok<AGROW>
    end
    S=(Xc'*Xc)/max(size(Xc,1)-numel(labels),1);
    if strcmp(mode,'diag')
        S=diag(diag(S));
    else
        lambda=0.2; S=(1-lambda)*S + lambda*mean(diag(S))*eye(d);
    end
    S=S + 1e-6*eye(d); invS=pinv(S);
    pred=cell(1,size(Ftest,1));
    for k=1:size(Ftest,1)
        scores=zeros(numel(labels),1);
        x=Ftest(k,:);
        for li=1:numel(labels)
            mu=means(li,:); scores(li)=x*invS*mu' - 0.5*mu*invS*mu' + log(pri(li)+eps);
        end
        [~,bi]=max(scores); pred{k}=labels{bi};
    end
end
function [Ftrain,Ftest] = zscore_train_test(Ftrain,Ftest)
    mu=mean(Ftrain,1); sd=std(Ftrain,0,1); sd(sd==0)=1;
    Ftrain=(Ftrain-mu)./sd; Ftest=(Ftest-mu)./sd;
end
function [acc,bacc] = metrics(pred,truey,labels)
    if isempty(pred), acc=NaN; bacc=NaN; return; end
    acc=mean(strcmp(pred,truey)); ba=[];
    for li=1:numel(labels)
        idx=strcmp(truey,labels{li}); if any(idx), ba(end+1)=mean(strcmp(pred(idx),truey(idx))); end %#ok<AGROW>
    end
    bacc=mean(ba);
end
function EEG = fast_load_epoched_set(set_path)
    S = load(set_path, '-mat'); if isfield(S,'EEG'), EEG=S.EEG; else, EEG=S; end
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(fileparts(set_path), char(EEG.data));
        fid=fopen(fdt_path,'rb','ieee-le'); if fid<0, error('Cannot open FDT: %s', fdt_path); end
        raw=fread(fid,[EEG.nbchan, EEG.pnts*EEG.trials],'float32=>double'); fclose(fid);
        EEG.data=reshape(raw,[EEG.nbchan, EEG.pnts, EEG.trials]);
    end
end
function Xf = fft_bandpass_segment(X, fs, lo, hi)
    X=double(X); n=size(X,2); if n<4, Xf=X; return; end
    X=X-mean(X,2); F=fft(X,[],2); freqs=(0:n-1)*fs/n;
    mask=(freqs>=lo & freqs<=hi) | (freqs>=fs-hi & freqs<=fs-lo);
    F(:,~mask)=0; Xf=real(ifft(F,[],2));
end
function [hand, mode, action] = condition_factors(code)
    if code <= 6, hand='L'; else, hand='R'; end
    pair=mod(code-1,6)+1;
    if pair<=2, mode='MI'; elseif pair<=4, mode='VMI'; else, mode='REAL'; end
    if mod(code,2)==1, action='Open'; else, action='Close'; end
end
function code = epoch_task_code(EEG,tr)
    code=NaN;
    if isfield(EEG,'epoch') && numel(EEG.epoch)>=tr && isfield(EEG.epoch(tr),'eventtype')
        et=EEG.epoch(tr).eventtype; if iscell(et), vals=et; else, vals={et}; end
        for i=1:numel(vals)
            s=char(string(vals{i})); tok=regexp(s,'T(\d\d)_task','tokens','once');
            if ~isempty(tok), code=str2double(tok{1}); return; end
        end
    end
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
        if strcmp(ys{i},labels{1}), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/max(n1,1); C2=C2/max(n2,1); R=C1+C2+eye(size(C1))*1e-10;
    [V,D]=eig(C1,R); [~,ord]=sort(diag(D),'descend'); V=V(:,ord); m=min(m,floor(size(V,2)/2));
    W=[V(:,1:m) V(:,end-m+1:end)]';
end
function F = csp_features(Xs,W)
    F=zeros(numel(Xs),size(W,1));
    for i=1:numel(Xs)
        Z=W*(Xs{i}-mean(Xs{i},2)); v=var(Z,0,2); F(i,:)=log((v/sum(v)+eps))';
    end
end
