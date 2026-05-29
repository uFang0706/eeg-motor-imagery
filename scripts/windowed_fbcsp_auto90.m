% Windowed CSP/FBCSP for Auto90 EEG epochs.
% Tests the timing hypotheses found by sliding-window ERD:
%   early_vmi: 0.0-0.8 s
%   main_erd: 2.2-3.2 s
%   late_rebound: 3.2-3.8 s
% Outputs LOSO nearest-centroid baseline results.

clear; clc;
project_dir = '/Users/yuwan/code/eeg';
eeglab_dir  = '/Users/yuwan/Documents/MATLAB/eeglab';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
out_dir = fullfile(out_root, 'logs', 'windowed_fbcsp_auto90');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

% Pure MATLAB implementation: no EEGLAB startup needed here because we manually
% load .set/.fdt files and use only channel data + epoch metadata.

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};
condition_names = {'L_MI_Open','L_MI_Close','L_VMI_Open','L_VMI_Close','L_REAL_Open','L_REAL_Close', ...
                   'R_MI_Open','R_MI_Close','R_VMI_Open','R_VMI_Close','R_REAL_Open','R_REAL_Close'}; %#ok<NASGU>
cls_tasks = {'Left_vs_Right','Open_vs_Close','MI_vs_VMI','MI_vs_REAL','VMI_vs_REAL'};
windows = {'early_vmi',0.0,0.8; 'main_erd',2.2,3.2; 'late_rebound',3.2,3.8; 'full_0_4',0.0,4.0};
bands = {'mu',8,13; 'beta',13,30; 'total',8,30};
m = 3;

% Load all trial data once.
Trials = struct('subject',{},'code',{},'hand',{},'mode',{},'action',{},'data',{},'times',{},'srate',{});
for s=1:numel(subjects)
    subj = subjects{s};
    fprintf('Loading %s\n', subj);
    EEG = fast_load_epoched_set(fullfile(epoch_dir, [subj '_epoched_8-30_auto90.set']));
    for tr=1:EEG.trials
        code = epoch_task_code(EEG,tr); if isnan(code), continue; end
        [hand,mode,action] = condition_factors(code);
        rec.subject = subj;
        rec.code = code;
        rec.hand = hand;
        rec.mode = mode;
        rec.action = action;
        rec.data = double(squeeze(EEG.data(:,:,tr))); % chan x time, already 8-30 filtered
        rec.times = double(EEG.times);
        rec.srate = EEG.srate;
        Trials(end+1) = rec; %#ok<SAGROW>
    end
end
fprintf('Loaded %d trials from %d subjects.\n', numel(Trials), numel(unique({Trials.subject})));

% Per-window/per-band CSP results.
res_path = fullfile(out_dir, 'window_band_csp_results.csv');
fid = fopen(res_path, 'w');
fprintf(fid, 'task,window,band,t0,t1,n_trials,subjects,labels,n_components,accuracy,balanced_accuracy\n');
for ti=1:numel(cls_tasks)
    task = cls_tasks{ti};
    for wi=1:size(windows,1)
        win_name = windows{wi,1}; t0 = windows{wi,2}; t1 = windows{wi,3};
        for bi=1:size(bands,1)
            band_name = bands{bi,1}; lo = bands{bi,2}; hi = bands{bi,3};
            specs = struct('window',win_name,'t0',t0,'t1',t1,'band',band_name,'lo',lo,'hi',hi);
            [acc,bacc,ntr,nsub,labstr] = run_multi_spec_csp_task(Trials, subjects, task, specs, m);
            fprintf(fid, '"%s","%s","%s",%.3f,%.3f,%d,%d,"%s",%d,%.10g,%.10g\n', task,win_name,band_name,t0,t1,ntr,nsub,labstr,m,acc,bacc);
            fprintf('CSP %s %s %s acc %.3f bacc %.3f\n', task, win_name, band_name, acc, bacc);
        end
    end
end
fclose(fid);

% FBCSP-style fused feature sets: concatenate CSP features from multiple bands/windows.
fuse_path = fullfile(out_dir, 'fused_fbcsp_results.csv');
fid = fopen(fuse_path, 'w');
fprintf(fid, 'task,feature_set,n_specs,n_trials,subjects,labels,n_components_each,accuracy,balanced_accuracy\n');
feature_sets = build_feature_sets(windows);
for ti=1:numel(cls_tasks)
    task = cls_tasks{ti};
    for fi=1:numel(feature_sets)
        fspec = feature_sets{fi};
        [acc,bacc,ntr,nsub,labstr] = run_multi_spec_csp_task(Trials, subjects, task, fspec.specs, m);
        fprintf(fid, '"%s","%s",%d,%d,%d,"%s",%d,%.10g,%.10g\n', task,fspec.name,numel(fspec.specs),ntr,nsub,labstr,m,acc,bacc);
        fprintf('FBCSP %s %s acc %.3f bacc %.3f\n', task, fspec.name, acc, bacc);
    end
end
fclose(fid);

% Also write per-subject predictions for best auditing later.
pred_path = fullfile(out_dir, 'fused_fbcsp_predictions.csv');
fid = fopen(pred_path, 'w');
fprintf(fid, 'task,feature_set,test_subject,true_label,pred_label\n');
for ti=1:numel(cls_tasks)
    task = cls_tasks{ti};
    for fi=1:numel(feature_sets)
        fspec = feature_sets{fi};
        [~,~,~,~,~,pred,truey,testsubj] = run_multi_spec_csp_task(Trials, subjects, task, fspec.specs, m);
        for k=1:numel(pred)
            fprintf(fid, '"%s","%s","%s","%s","%s"\n', task,fspec.name,testsubj{k},truey{k},pred{k});
        end
    end
end
fclose(fid);

fprintf('Windowed CSP/FBCSP outputs written to %s\n', out_dir);

function EEG = fast_load_epoched_set(set_path)
    S = load(set_path, '-mat');
    if isfield(S, 'EEG')
        EEG = S.EEG;
    else
        EEG = S;
    end
    if ischar(EEG.data) || isstring(EEG.data)
        fdt_path = fullfile(fileparts(set_path), char(EEG.data));
        fid = fopen(fdt_path, 'rb', 'ieee-le');
        if fid < 0, error('Cannot open FDT: %s', fdt_path); end
        raw = fread(fid, [EEG.nbchan, EEG.pnts * EEG.trials], 'float32=>double');
        fclose(fid);
        if numel(raw) ~= EEG.nbchan * EEG.pnts * EEG.trials
            error('Unexpected FDT size for %s', fdt_path);
        end
        EEG.data = reshape(raw, [EEG.nbchan, EEG.pnts, EEG.trials]);
    end
end
function feature_sets = build_feature_sets(windows)
    mu = [8 13]; beta = [13 30]; total = [8 30]; %#ok<NASGU>
    feature_sets = {};
    for wi=1:size(windows,1)
        wn = windows{wi,1}; t0 = windows{wi,2}; t1 = windows{wi,3};
        feature_sets{end+1} = make_set([wn '_mu_beta'], {make_spec(wn,t0,t1,'mu',8,13), make_spec(wn,t0,t1,'beta',13,30)}); %#ok<AGROW>
        feature_sets{end+1} = make_set([wn '_mu_beta_total'], {make_spec(wn,t0,t1,'mu',8,13), make_spec(wn,t0,t1,'beta',13,30), make_spec(wn,t0,t1,'total',8,30)}); %#ok<AGROW>
    end
    % Hypothesis-driven combinations.
    specs = {};
    for wi=1:3 % exclude full_0_4
        wn = windows{wi,1}; t0 = windows{wi,2}; t1 = windows{wi,3};
        specs{end+1} = make_spec(wn,t0,t1,'mu',8,13); %#ok<AGROW>
        specs{end+1} = make_spec(wn,t0,t1,'beta',13,30); %#ok<AGROW>
    end
    feature_sets{end+1} = make_set('three_windows_mu_beta', specs);
    specs2 = {};
    for wi=1:3
        wn = windows{wi,1}; t0 = windows{wi,2}; t1 = windows{wi,3};
        specs2{end+1} = make_spec(wn,t0,t1,'mu',8,13); %#ok<AGROW>
        specs2{end+1} = make_spec(wn,t0,t1,'beta',13,30); %#ok<AGROW>
        specs2{end+1} = make_spec(wn,t0,t1,'total',8,30); %#ok<AGROW>
    end
    feature_sets{end+1} = make_set('three_windows_mu_beta_total', specs2);
end
function s = make_spec(window,t0,t1,band,lo,hi)
    s = struct('window',window,'t0',t0,'t1',t1,'band',band,'lo',lo,'hi',hi);
end
function fs = make_set(name, specs_cell)
    fs.name = name;
    fs.specs = [specs_cell{:}];
end
function [acc,bacc,ntr,nsub,labstr,pred,truey,testsubj] = run_multi_spec_csp_task(Trials, subjects, task, specs, m)
    Xbase={}; ys={}; ss={};
    for i=1:numel(Trials)
        [keep,label] = task_label(task, Trials(i).hand, Trials(i).mode, Trials(i).action);
        if ~keep, continue; end
        Xbase{end+1} = Trials(i); %#ok<AGROW>
        ys{end+1} = label; %#ok<AGROW>
        ss{end+1} = Trials(i).subject; %#ok<AGROW>
    end
    labels=unique(ys); labstr=strjoin(labels,'/'); ntr=numel(ys); nsub=numel(unique(ss));
    pred={}; truey={}; testsubj={};
    if numel(labels) ~= 2 || ntr == 0
        acc=NaN; bacc=NaN; return;
    end
    for si=1:numel(subjects)
        test_subject=subjects{si}; train_idx=find(~strcmp(ss,test_subject)); test_idx=find(strcmp(ss,test_subject));
        if isempty(train_idx) || isempty(test_idx), continue; end
        Ftrain=[]; Ftest=[];
        for spi=1:numel(specs)
            Xtrain = make_Xs(Xbase(train_idx), specs(spi));
            Xtest = make_Xs(Xbase(test_idx), specs(spi));
            W = csp_filters(Xtrain, ys(train_idx), labels, m);
            Ft = csp_features(Xtrain, W); Fs = csp_features(Xtest, W);
            Ftrain = [Ftrain Ft]; %#ok<AGROW>
            Ftest = [Ftest Fs]; %#ok<AGROW>
        end
        mu=mean(Ftrain,1); sd=std(Ftrain,0,1); sd(sd==0)=1;
        Ftrain=(Ftrain-mu)./sd; Ftest=(Ftest-mu)./sd;
        cent=zeros(numel(labels), size(Ftrain,2));
        for li=1:numel(labels), cent(li,:)=mean(Ftrain(strcmp(ys(train_idx),labels{li}),:),1); end
        for k=1:numel(test_idx)
            d=sum((cent - Ftest(k,:)).^2,2); [~,bi]=min(d);
            pred{end+1}=labels{bi}; truey{end+1}=ys{test_idx(k)}; testsubj{end+1}=test_subject; %#ok<AGROW>
        end
    end
    acc=mean(strcmp(pred,truey)); ba=[];
    for li=1:numel(labels)
        idx=strcmp(truey,labels{li}); ba(end+1)=mean(strcmp(pred(idx), truey(idx))); %#ok<AGROW>
    end
    bacc=mean(ba);
end
function Xs = make_Xs(recs, spec)
    Xs = cell(1,numel(recs));
    for i=1:numel(recs)
        r = recs{i};
        idx = r.times >= spec.t0*1000 & r.times <= spec.t1*1000;
        X = r.data(:,idx);
        Xs{i} = fft_bandpass_segment(X, r.srate, spec.lo, spec.hi);
    end
end
function Xf = fft_bandpass_segment(X, fs, lo, hi)
    % FFT rectangular band selection. Input is already 8-30 Hz; this gives simple Mu/Beta splits without toolbox dependencies.
    X = double(X);
    n = size(X,2);
    if n < 4, Xf = X; return; end
    X = X - mean(X,2);
    F = fft(X, [], 2);
    freqs = (0:n-1) * fs / n;
    mask = (freqs >= lo & freqs <= hi) | (freqs >= fs-hi & freqs <= fs-lo);
    F(:, ~mask) = 0;
    Xf = real(ifft(F, [], 2));
end
function [hand, mode, action] = condition_factors(code)
    if code <= 6, hand = 'L'; else, hand = 'R'; end
    pair = mod(code-1, 6) + 1;
    if pair <= 2, mode='MI'; elseif pair <= 4, mode='VMI'; else, mode='REAL'; end
    if mod(code,2)==1, action='Open'; else, action='Close'; end
end
function code = epoch_task_code(EEG, tr)
    code = NaN;
    if isfield(EEG,'epoch') && numel(EEG.epoch)>=tr && isfield(EEG.epoch(tr),'eventtype')
        et=EEG.epoch(tr).eventtype;
        if iscell(et), vals=et; else, vals={et}; end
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
        if strcmp(ys{i}, labels{1}), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
    end
    C1=C1/max(n1,1); C2=C2/max(n2,1);
    % Tiny regularization for numerical stability.
    R = C1 + C2 + eye(size(C1))*1e-10;
    [V,D]=eig(C1, R); [~,ord]=sort(diag(D),'descend'); V=V(:,ord);
    m = min(m, floor(size(V,2)/2));
    W=[V(:,1:m) V(:,end-m+1:end)]';
end
function F = csp_features(Xs, W)
    F=zeros(numel(Xs), size(W,1));
    for i=1:numel(Xs)
        Z=W*(Xs{i}-mean(Xs{i},2)); v=var(Z,0,2); F(i,:)=log((v/sum(v)+eps))';
    end
end
