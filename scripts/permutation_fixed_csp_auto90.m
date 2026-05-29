% Fixed-model permutation checks for Auto90 focused CSP findings.
% Pure MATLAB: manually load .set/.fdt, no EEGLAB startup.
% Important: model/window/m/classifier are fixed from prior focused analysis;
% this script does NOT re-select the best model inside permutations.

clear; clc;
rng(20260426, 'twister');
project_dir = '/Users/yuwan/code/eeg';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
out_dir = fullfile(out_root, 'logs', 'windowed_fbcsp_auto90', 'fixed_model_permutation');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
complete_subjects = {'sub001','sub002','sub007','sub013','sub015','sub06','sub08'};

% Keep this moderate so it is usable from batch. Resolution is ~1/(n_perm+1).
n_perm = 1000;

configs = {
    'MI_vs_VMI_early_total_all13','MI_vs_VMI',0.0,0.8,8,30,4,'centroid','all13';
    'MI_vs_VMI_early_total_complete7','MI_vs_VMI',0.0,0.8,8,30,2,'diaglda','complete7';
    'VMI_vs_REAL_early_total_all13','VMI_vs_REAL',0.0,0.8,8,30,2,'diaglda','all13';
    'VMI_vs_REAL_early_total_complete7','VMI_vs_REAL',0.0,0.8,8,30,3,'reglda','complete7';
    'Left_vs_Right_late_mu_all13','Left_vs_Right',3.2,3.8,8,13,3,'reglda','all13';
};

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

summary_path = fullfile(out_dir, 'fixed_model_permutation_summary.csv');
null_path = fullfile(out_dir, 'fixed_model_permutation_null.csv');
subj_path = fullfile(out_dir, 'fixed_model_subject_stats.csv');
report_path = fullfile(out_dir, 'fixed_model_permutation_report.md');

sfid = fopen(summary_path, 'w');
fprintf(sfid, 'config,task,subset,n_subjects,n_trials,m,classifier,observed_accuracy,observed_bacc,n_perm,trial_label_perm_p_ge,signflip_p_ge,subjects_above_chance,binomial_p_ge,subject_median_bacc\n');
nfid = fopen(null_path, 'w');
fprintf(nfid, 'config,perm_index,accuracy,balanced_accuracy\n');
subfid = fopen(subj_path, 'w');
fprintf(subfid, 'config,subject,n_trials,accuracy,balanced_accuracy,excess_bacc\n');

report_lines = {};
report_lines{end+1} = '# Fixed-model permutation check';
report_lines{end+1} = '';
report_lines{end+1} = sprintf('Generated: %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
report_lines{end+1} = '';
report_lines{end+1} = sprintf('Permutations per config: `%d`.', n_perm);
report_lines{end+1} = '';
report_lines{end+1} = 'Labels were permuted within each subject, and the LOSO CSP/classifier pipeline was rerun with the model configuration fixed. This is a screening permutation, not a full block-aware test because explicit block IDs were not available in the focused output.';
report_lines{end+1} = '';
report_lines{end+1} = '| config | subset | n | observed bACC | label-perm p>=obs | sign-flip p>=obs | subj > .5 | binomial p>= | median subj bACC |';
report_lines{end+1} = '|---|---:|---:|---:|---:|---:|---:|---:|---:|';

for ci=1:size(configs,1)
    cfg.name = configs{ci,1}; cfg.task = configs{ci,2}; cfg.t0 = configs{ci,3}; cfg.t1 = configs{ci,4};
    cfg.lo = configs{ci,5}; cfg.hi = configs{ci,6}; cfg.m = configs{ci,7}; cfg.clf = configs{ci,8}; cfg.subset = configs{ci,9};
    if strcmp(cfg.subset, 'all13'), subset_subjects = subjects; else, subset_subjects = complete_subjects; end
    fprintf('\nConfig %d/%d: %s\n', ci, size(configs,1), cfg.name);

    Data = prepare_config_data(Trials, subset_subjects, cfg);
    [pred,truey,testsubj,labels] = run_loso_prepared(Data, cfg.m, cfg.clf, []);
    [obs_acc, obs_bacc] = metrics(pred,truey,labels);
    [subj_stats, subject_bacc] = per_subject_stats(pred,truey,testsubj,labels,subset_subjects);
    excess = subject_bacc - 0.5;
    sign_p = exact_signflip_p(excess, mean(excess));
    n_above = sum(subject_bacc > 0.5);
    binom_p = binomial_tail(numel(subject_bacc), n_above, 0.5);
    med_subj = median(subject_bacc);

    null_acc = zeros(n_perm,1); null_bacc = zeros(n_perm,1);
    for pi=1:n_perm
        perm_y = permute_labels_within_subject(Data.y, Data.subject);
        [pp,tt,~,~] = run_loso_prepared(Data, cfg.m, cfg.clf, perm_y);
        [null_acc(pi), null_bacc(pi)] = metrics(pp,tt,labels);
        fprintf(nfid, '"%s",%d,%.10g,%.10g\n', cfg.name, pi, null_acc(pi), null_bacc(pi));
        if mod(pi,100)==0, fprintf('  perm %d/%d, null bACC %.3f\n', pi, n_perm, null_bacc(pi)); end
    end
    label_perm_p = (1 + sum(null_bacc >= obs_bacc)) / (n_perm + 1);

    fprintf(sfid, '"%s","%s","%s",%d,%d,%d,"%s",%.10g,%.10g,%d,%.10g,%.10g,%d,%.10g,%.10g\n', ...
        cfg.name,cfg.task,cfg.subset,numel(unique(Data.subject)),numel(Data.y),cfg.m,cfg.clf,obs_acc,obs_bacc,n_perm,label_perm_p,sign_p,n_above,binom_p,med_subj);
    for si=1:size(subj_stats,1)
        fprintf(subfid, '"%s","%s",%d,%.10g,%.10g,%.10g\n', cfg.name, subj_stats{si,1}, subj_stats{si,2}, subj_stats{si,3}, subj_stats{si,4}, subj_stats{si,4}-0.5);
    end
    report_lines{end+1} = sprintf('| `%s` | %s | %d | %.4f | %.4g | %.4g | %d/%d | %.4g | %.4f |', ...
        cfg.name, cfg.subset, numel(Data.y), obs_bacc, label_perm_p, sign_p, n_above, numel(subject_bacc), binom_p, med_subj);
end

fclose(sfid); fclose(nfid); fclose(subfid);
report_lines{end+1} = '';
report_lines{end+1} = 'Interpretation caveats:';
report_lines{end+1} = '- The primary p-value above reruns the fixed LOSO CSP pipeline under subject-wise label shuffling.';
report_lines{end+1} = '- The sign-flip and binomial tests summarize subject-level consistency and are intentionally conservative/coarse with only 7-13 subjects.';
report_lines{end+1} = '- A future stricter test should use real block/run identifiers if recoverable from events.';
write_lines(report_path, report_lines);
fprintf('\nWrote permutation outputs to %s\n', out_dir);

function Data = prepare_config_data(Trials, subjects, cfg)
    Xs = {}; ys = {}; ss = {};
    for i=1:numel(Trials)
        if ~any(strcmp(subjects, Trials(i).subject)), continue; end
        [keep,label] = task_label(cfg.task, Trials(i).hand, Trials(i).mode, Trials(i).action);
        if ~keep, continue; end
        idx = Trials(i).times >= cfg.t0*1000 & Trials(i).times <= cfg.t1*1000;
        X = Trials(i).data(:,idx);
        Xs{end+1} = fft_bandpass_segment(X, Trials(i).srate, cfg.lo, cfg.hi); %#ok<AGROW>
        ys{end+1} = label; ss{end+1} = Trials(i).subject; %#ok<AGROW>
    end
    Data.Xs = Xs; Data.y = ys; Data.subject = ss; Data.subjects = subjects; Data.labels = unique(ys);
end
function [pred,truey,testsubj,labels] = run_loso_prepared(Data, m, clf, override_y)
    if isempty(override_y), ys = Data.y; else, ys = override_y; end
    labels = Data.labels; pred = {}; truey = {}; testsubj = {};
    for si=1:numel(Data.subjects)
        subj = Data.subjects{si}; train_idx=find(~strcmp(Data.subject,subj)); test_idx=find(strcmp(Data.subject,subj));
        if isempty(train_idx) || isempty(test_idx), continue; end
        Xtrain = Data.Xs(train_idx); Xtest = Data.Xs(test_idx);
        W = csp_filters(Xtrain, ys(train_idx), labels, m);
        Ftrain = csp_features(Xtrain, W); Ftest = csp_features(Xtest, W);
        [Ftrain,Ftest] = zscore_train_test(Ftrain,Ftest);
        p = classify_features(Ftrain, ys(train_idx), Ftest, labels, clf);
        for k=1:numel(p)
            pred{end+1} = p{k}; truey{end+1} = ys{test_idx(k)}; testsubj{end+1}=subj; %#ok<AGROW>
        end
    end
end
function py = permute_labels_within_subject(y, subj)
    py = y;
    us = unique(subj);
    for si=1:numel(us)
        idx = find(strcmp(subj, us{si}));
        py(idx) = y(idx(randperm(numel(idx))));
    end
end
function [rows, baccs] = per_subject_stats(pred,truey,testsubj,labels,subjects)
    rows = {}; baccs = nan(numel(subjects),1);
    for si=1:numel(subjects)
        subj = subjects{si}; idx=strcmp(testsubj,subj);
        [a,b] = metrics(pred(idx),truey(idx),labels);
        rows(end+1,:) = {subj, sum(idx), a, b}; %#ok<AGROW>
        baccs(si)=b;
    end
end
function p = exact_signflip_p(excess, obs_mean)
    n = numel(excess); vals = zeros(2^n,1);
    for mask=0:(2^n-1)
        signs = ones(n,1);
        for k=1:n
            if bitget(mask,k), signs(k)=-1; end
        end
        vals(mask+1)=mean(signs.*excess);
    end
    p = mean(vals >= obs_mean - 1e-12);
end
function p = binomial_tail(n,k,p0)
    p = 0;
    for j=k:n
        p = p + nchoosek(n,j) * (p0^j) * ((1-p0)^(n-j));
    end
end
function write_lines(path, lines)
    fid=fopen(path,'w');
    for i=1:numel(lines), fprintf(fid,'%s\n',lines{i}); end
    fclose(fid);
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
        scores=zeros(numel(labels),1); x=Ftest(k,:);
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
