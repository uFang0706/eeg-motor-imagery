% Compute and plot CSP spatial patterns for the main Auto90 configs.
% Pure MATLAB: manually load .set/.fdt, no EEGLAB startup.
% Generates topomap-style plots showing which channels drive the CSP separation.

clear; clc;
project_dir = '/Users/yuwan/code/eeg';
out_root = fullfile(project_dir, 'derivatives', 'eeglab');
epoch_dir = fullfile(out_root, '05_epoched');
fig_dir = fullfile(out_root, 'logs', 'windowed_fbcsp_auto90', 'csp_patterns');
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

subjects = {'sub001','sub002','sub003','sub004','sub005','sub007','sub008', ...
            'sub011','sub012','sub013','sub015','sub06','sub08'};

% Channel layout: 3D positions (theta,radius in polar, X/Y/Z cartesian)
% From channel_labels.csv
ch_labels = {'Fp1','Fz','F3','F7','FT9','FC5','FC1','C3','T7','TP9','CP5','CP1','Pz','P3','P7','O1','Oz','O2','P4','P8','TP10','CP6','CP2','Cz','C4','T8','FT10','FC6','FC2','F4','F8','Fp2'};
% theta (deg, -180 to 180), radius (0=center, 1=edge)
ch_theta = [ -17.926,   0, -39.947, -53.913, -71.607, -69.332, -44.925, -90, -90, -108.393, -110.668, -135.075, 180, -140.053, -126.087, -162.074, 180, 162.074, 140.103, 126.133, 108.393, 110.668, 135.075, 0, 90, 90, 71.607, 69.332, 44.925, 39.897, 53.867, 17.926];
ch_radius = [0.5149, 0.2534, 0.3446, 0.5281, 0.6649, 0.4082, 0.1812, 0.2667, 0.5332, 0.6649, 0.4082, 0.1812, 0.2534, 0.3446, 0.5281, 0.5149, 0.5067, 0.5149, 0.3445, 0.5281, 0.6649, 0.4082, 0.1812, 0, 0.2667, 0.5332, 0.6649, 0.4082, 0.1812, 0.3445, 0.5281, 0.5149];
n_ch = numel(ch_labels);

% Configs: {name, task, t0, t1, lo, hi, m, plot_band, description}
configs = {
    'MI_vs_VMI_early_total', 'MI_vs_VMI', 0.0, 0.8, 8, 30, 4, '8-30 Hz', 'MI vs VMI, 0.0-0.8 s, total band';
    'VMI_vs_REAL_early_total', 'VMI_vs_REAL', 0.0, 0.8, 8, 30, 2, '8-30 Hz', 'VMI vs REAL, 0.0-0.8 s, total band';
    'Left_vs_Right_late_mu', 'Left_vs_Right', 3.2, 3.8, 8, 13, 3, '8-13 Hz', 'Left vs Right, 3.2-3.8 s, Mu band';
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

% Compute per-fold CSP patterns, aggregate across LOSO folds
for ci=1:size(configs,1)
    cfg.name = configs{ci,1}; cfg.task = configs{ci,2};
    cfg.t0 = configs{ci,3}; cfg.t1 = configs{ci,4};
    cfg.lo = configs{ci,5}; cfg.hi = configs{ci,6}; cfg.m = configs{ci,7};
    cfg.band = configs{ci,8}; cfg.desc = configs{ci,9};
    fprintf('\nConfig %d/%d: %s\n', ci, size(configs,1), cfg.name);

    Data = prepare_config_data(Trials, subjects, cfg);
    labels = Data.labels;

    % Accumulate spatial patterns across LOSO folds
    % For each fold, we get (2*m) spatial patterns
    n_pat = 2 * cfg.m;
    pat_sum = zeros(n_ch, n_pat);
    w_sum = zeros(n_ch * n_pat, 1);  % flatten filters for averaging
    fold_w = []; fold_pattern = [];

    for si=1:numel(subjects)
        subj = subjects{si};
        train_idx = find(~strcmp(Data.subject, subj));
        test_idx = find(strcmp(Data.subject, subj));
        if isempty(train_idx) || isempty(test_idx), continue; end

        Xtrain = Data.Xs(train_idx);
        ytrain = Data.y(train_idx);

        % Compute CSP
        C1=0; C2=0; n1=0; n2=0;
        for i=1:numel(Xtrain)
            X=Xtrain{i}; X=X-mean(X,2); C=(X*X')/(trace(X*X')+eps);
            if strcmp(ytrain{i},labels{1}), C1=C1+C; n1=n1+1; else, C2=C2+C; n2=n2+1; end
        end
        C1=C1/max(n1,1); C2=C2/max(n2,1); R=C1+C2+eye(size(C1))*1e-10;
        [V,D]=eig(C1,R); [~,ord]=sort(diag(D),'descend'); V=V(:,ord);
        m_eff = min(cfg.m, floor(size(V,2)/2));
        W = [V(:,1:m_eff) V(:,end-m_eff+1:end)]';

        % Normalize sign: make the pattern for first CSP component positive at C3/C4
        % C3 index=8, C4 index=25
        c3_idx = find(strcmp(ch_labels,'C3'));
        c4_idx = find(strcmp(ch_labels,'C4'));
        for ki=1:size(W,1)
            if sign(W(ki,c3_idx)) * sign(W(ki,c4_idx)) < 0 && abs(W(ki,c3_idx)) > abs(W(ki,c4_idx))
                W(ki,:) = -W(ki,:);
            elseif sign(W(ki,c3_idx)) * sign(W(ki,c4_idx)) < 0 && abs(W(ki,c4_idx)) > abs(W(ki,c3_idx))
                W(ki,:) = -W(ki,:);
            elseif sign(W(ki,c3_idx)) < 0 && abs(W(ki,c3_idx)) > abs(W(ki,c4_idx))
                W(ki,:) = -W(ki,:);
            elseif sign(W(ki,c4_idx)) < 0 && abs(W(ki,c4_idx)) > abs(W(ki,c3_idx))
                W(ki,:) = -W(ki,:);
            end
        end

        % Standard CSP spatial pattern: A = R^-1 * [C1;C2] * W'
        % Dimensions: R^-1 (32x32), Ci (32x32), W' (32x2m) -> (32x2m)
        % Then transpose to (2m x 32) to match W
        Rinv = pinv(R);
        pattern = zeros(size(W));  % (2m x 32)
        for li=1:numel(labels)
            idx = find(strcmp(ytrain, labels{li}));
            Ci = 0; ni = 0;
            for j=1:numel(idx)
                X = Xtrain{idx(j)}; X = X - mean(X,2);
                Ci = Ci + (X*X')/(trace(X*X')+eps); ni = ni + 1;
            end
            Ci = Ci / max(ni,1);
            pattern = pattern + (Rinv * Ci * W')';  % (2m x 32)
        end

        fold_w = [fold_w; reshape(W', [1, n_ch, n_pat])]; %#ok<AGROW>
        % pattern is (2m x 32) -> (n_pat x n_ch); keep as n_folds x n_ch x n_pat
        fold_pattern = cat(1, fold_pattern, reshape(pattern, [1, n_ch, n_pat])); %#ok<AGROW>
        pat_sum = pat_sum + pattern';
        w_sum = w_sum + reshape(W', [n_ch*n_pat, 1]);
    end
    n_folds = size(fold_w,1);

    % Mean patterns across folds
    mean_pattern = pat_sum / n_folds;
    m_eff = cfg.m;
    n_pat = 2 * m_eff;
    n_cols = m_eff;

    % --- Figure 1: Mean spatial patterns (topomaps) ---
    f1 = figure('Position', [100, 100, 400*n_cols, 600], 'Color','white');

    % mean_pattern is (n_ch x n_pat): channels x pattern_components
    % CSP component ki -> all channels -> use mean_pattern(:,ki)

    % Layout: 2 rows x m_eff columns
    % Row 1: CSP1..CSPm_eff = class1-prominent
    % Row 2: CSP(n_pat-m_eff+1)..CSPn_pat = class2-prominent (mirror)
    % NOTE: CSP1 = most class1, CSP(n_pat) = most class2
    % So row2 shows the mirror CSPs in reverse order to match
    for ki=1:m_eff
        subplot(2, m_eff, ki);
        topoplot_stochastic(mean_pattern(:,ki), ch_theta, ch_radius, n_ch);
        title(sprintf('CSP%d %s\n(%s)', ki, labels{1}, labels{2}), 'FontSize',9);
        colorbar; caxis auto;
    end
    for ki=1:m_eff
        % CSP(n_pat-m_eff+ki) is the mirror of CSPki
        subplot(2, m_eff, m_eff + ki);
        topoplot_stochastic(mean_pattern(:,n_pat-m_eff+ki), ch_theta, ch_radius, n_ch);
        title(sprintf('CSP%d %s\n(%s)', n_pat-m_eff+ki, labels{2}, labels{1}), 'FontSize',9);
        colorbar; caxis auto;
    end
    sgtitle({cfg.desc, [cfg.band ', m=' num2str(m_eff) ', n=' num2str(n_folds) ' LOSO folds']}, 'FontSize',11);
    f1_name = fullfile(fig_dir, [cfg.name '_mean_patterns.png']);
    saveas(f1, f1_name);
    fprintf('  Saved: %s\n', f1_name);
    close(f1);

    % --- Figure 2: Per-fold pattern stability (mean across folds for each component) ---
    % fold_pattern is n_folds x 1 x n_pat
    % fold_pattern(f,:,k) = all channels, fold f, component k
    f2 = figure('Position', [100, 100, 400*n_cols, 600], 'Color','white');
    for ki=1:m_eff
        subplot(2, m_eff, ki);
        mpat = mean(fold_pattern(:,:,ki), 1);  % mean across folds -> 1 x n_ch
        mpat = reshape(mpat, [n_ch, 1]);
        topoplot_stochastic(mpat, ch_theta, ch_radius, n_ch);
        title(sprintf('CSP%d mean\nacross folds', ki), 'FontSize',9);
        colorbar; caxis auto;
    end
    for ki=1:m_eff
        subplot(2, m_eff, m_eff + ki);
        mpat = mean(fold_pattern(:,:,n_pat-m_eff+ki), 1);
        mpat = reshape(mpat, [n_ch, 1]);
        topoplot_stochastic(mpat, ch_theta, ch_radius, n_ch);
        title(sprintf('CSP%d mean\nacross folds', n_pat-m_eff+ki), 'FontSize',9);
        colorbar; caxis auto;
    end
    sgtitle({[cfg.name ' per-fold mean patterns'], [cfg.band ', ' num2str(n_folds) ' folds']}, 'FontSize',11);
    f2_name = fullfile(fig_dir, [cfg.name '_perfold_patterns.png']);
    saveas(f2, f2_name);
    fprintf('  Saved: %s\n', f2_name);
    close(f2);

    % --- Figure 3: Channel contribution summary (bar of abs(pattern) at motor channels) ---
    motor_chs = {'C3','Cz','C4','FC1','FC2','CP1','CP2','FC5','FC6','CP5','CP6'};
    motor_idx = find(ismember(ch_labels, motor_chs));
    f3 = figure('Position', [100, 100, 700, 400], 'Color','white');
    pat_abs = abs(mean_pattern);
    % Normalize so max=1 for readability
    pat_norm = pat_abs ./ max(pat_abs(:));
    bar(1:n_pat, pat_norm(motor_idx,:)', 'EdgeColor','none');
    set(gca, 'XTick', 1:n_pat, 'XTickLabel', arrayfun(@(x)sprintf('CSP%d',x), 1:n_pat, 'UniformOutput',false));
    ylabel('Normalized |pattern|'); xlabel('CSP component');
    legend(motor_chs, 'Location','best', 'FontSize',7);
    title({cfg.desc, ['Motor channel pattern weights (' cfg.band ')']}, 'FontSize',10);
    grid on; ylim([0 1.05]);
    f3_name = fullfile(fig_dir, [cfg.name '_motor_channel_weights.png']);
    saveas(f3, f3_name);
    fprintf('  Saved: %s\n', f3_name);
    close(f3);

    % --- Figure 4: All-channel topomap for each CSP component ---
    f4 = figure('Position', [100, 100, 400*n_cols, 300], 'Color','white');
    col_range = max(abs(mean_pattern(:)));
    for ki=1:n_pat
        subplot(1, n_pat, ki);
        topoplot_stochastic(mean_pattern(:,ki), ch_theta, ch_radius, n_ch);
        title(sprintf('CSP%d', ki), 'FontSize',10);
        colorbar; caxis([-col_range col_range]);
        if ki==1, ylabel(labels{1}, 'FontSize',10); elseif ki==n_pat, ylabel(labels{2}, 'FontSize',10); end
    end
    sgtitle({cfg.desc, [cfg.band]}, 'FontSize',11);
    f4_name = fullfile(fig_dir, [cfg.name '_allchan_topomaps.png']);
    saveas(f4, f4_name);
    fprintf('  Saved: %s\n', f4_name);
    close(f4);

    % Print key channel weights for top CSP components
    % mean_pattern is (n_ch x n_pat), so sort across channels for component ki
    fprintf('\n  Key motor-channel weights for %s:\n', cfg.name);
    for ki=[1 2 n_pat n_pat-1]
        [~,sort_idx] = sort(abs(mean_pattern(:,ki)), 'descend');
        fprintf('    CSP%d: ', ki);
        for kj=1:min(5, n_ch)
            chn = ch_labels{sort_idx(kj)};
            val = mean_pattern(sort_idx(kj), ki);
            fprintf('%s(%.3f) ', chn, val);
        end
        fprintf('\n');
    end
end

fprintf('\nAll CSP pattern figures saved to %s\n', fig_dir);

% --- Nested functions ---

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

function topoplot_stochastic(vals, theta, radius, n_ch)
    vals = vals(:)';
    theta = theta(:)'; radius = radius(:)';
    % Remove NaN values for interpolation
    valid = ~isnan(vals) & ~isnan(theta) & ~isnan(radius);
    xv = theta(valid); yv = radius(valid); vv = vals(valid);
    if numel(xv) < 4, warning('Not enough valid points'); return; end
    % Convert polar to 2D cartesian
    x = radius .* cosd(theta); y = radius .* sind(theta);
    x_valid = radius(valid) .* cosd(theta(valid));
    y_valid = radius(valid) .* sind(theta(valid));
    % Use nearest-interpolated grid for a topomap effect
    xi = linspace(-1.1, 1.1, 100); yi = linspace(-1.1, 1.1, 100);
    [XI,YI] = meshgrid(xi,yi);
    % Interpolate
    try
        F = scatteredInterpolant(x_valid', y_valid', vv', 'natural');
        ZI = F(XI, YI);
    catch
        F = scatteredInterpolant(x_valid', y_valid', vv', 'nearest');
        ZI = F(XI, YI);
    end
    % Mask outside unit circle
    mask = sqrt(XI.^2 + YI.^2) > 1.05;
    ZI(mask) = NaN;
    imagesc(xi, yi, ZI);
    axis equal off;
    colormap jet;
    % Draw head outline
    hold on;
    theta_head = linspace(-pi, pi, 100);
    plot(cos(theta_head), sin(theta_head), 'k-', 'LineWidth', 1.5);
    % Draw nose
    plot([0 0 -0.08], [0.95 1.05 0.95], 'k-', 'LineWidth', 1.5);
    % Mark electrode positions
    scatter(x, y, 25, vals, 'filled', 'MarkerEdgeColor','k', 'LineWidth',0.5);
    hold off;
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
