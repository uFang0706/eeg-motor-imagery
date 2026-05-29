% Plot focused best-window CSP analysis summaries.
clear; clc;
out_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/windowed_fbcsp_auto90/focused_best_models';
T = readtable(fullfile(out_dir, 'model_comparison_summary.csv'), 'TextType','string');
S = readtable(fullfile(out_dir, 'per_subject_accuracy.csv'), 'TextType','string');
fig_dir = fullfile(out_dir, 'figures'); if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

% Figure 1: top config comparison all13 vs complete7.
configs = unique(T.config, 'stable');
mean_all = zeros(numel(configs),1); mean_comp=zeros(numel(configs),1);
max_all=zeros(numel(configs),1); max_comp=zeros(numel(configs),1);
for i=1:numel(configs)
    idxa = T.config==configs(i) & T.subset=="all13";
    idxc = T.config==configs(i) & T.subset=="complete7";
    mean_all(i)=mean(T.balanced_accuracy(idxa)); mean_comp(i)=mean(T.balanced_accuracy(idxc));
    max_all(i)=max(T.balanced_accuracy(idxa)); max_comp(i)=max(T.balanced_accuracy(idxc));
end
h=figure('Visible','off','Color','w','Position',[100 100 1200 520]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
nexttile; bar([mean_all mean_comp]); ylim([0.45 0.65]); grid on; yline(0.5,'--');
set(gca,'XTickLabel',short_names(configs),'XTickLabelRotation',35); ylabel('mean bACC across m/classifiers'); legend({'all13','complete7'},'Location','northwest'); title('Robustness by config');
nexttile; bar([max_all max_comp]); ylim([0.45 0.65]); grid on; yline(0.5,'--');
set(gca,'XTickLabel',short_names(configs),'XTickLabelRotation',35); ylabel('best bACC'); legend({'all13','complete7'},'Location','northwest'); title('Best score by config');
exportgraphics(h, fullfile(fig_dir,'config_robustness_all13_vs_complete7.png'), 'Resolution', 180); close(h);

% Figure 2: per-subject for best all13 and best complete7.
best_all = T(T.subset=="all13",:); [~,ia]=max(best_all.balanced_accuracy); ba=best_all(ia,:);
best_comp = T(T.subset=="complete7" & T.task=="MI_vs_VMI",:); [~,ic]=max(best_comp.balanced_accuracy); bc=best_comp(ic,:);
Sa = S(S.config==ba.config & S.m==ba.m & S.classifier==ba.classifier & S.subset=="all13",:);
Sc = S(S.config==bc.config & S.m==bc.m & S.classifier==bc.classifier & S.subset=="complete7",:);
[~,ord]=sort(Sa.balanced_accuracy,'descend'); Sa=Sa(ord,:);
[~,ord]=sort(Sc.balanced_accuracy,'descend'); Sc=Sc(ord,:);
h=figure('Visible','off','Color','w','Position',[100 100 1250 560]);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
nexttile; bar(Sa.balanced_accuracy); ylim([0.25 0.9]); grid on; yline(0.5,'--');
set(gca,'XTick',1:height(Sa),'XTickLabel',Sa.subject,'XTickLabelRotation',45); ylabel('bACC'); title(sprintf('all13 best: %s m%d %s', ba.config, ba.m, ba.classifier), 'Interpreter','none');
nexttile; bar(Sc.balanced_accuracy); ylim([0.25 0.9]); grid on; yline(0.5,'--');
set(gca,'XTick',1:height(Sc),'XTickLabel',Sc.subject,'XTickLabelRotation',45); ylabel('bACC'); title(sprintf('complete7 MI best: %s m%d %s', bc.config, bc.m, bc.classifier), 'Interpreter','none');
exportgraphics(h, fullfile(fig_dir,'mi_vs_vmi_subject_level_bacc.png'), 'Resolution', 180); close(h);

fprintf('Wrote figures to %s\n', fig_dir);

function names = short_names(configs)
    names = strings(size(configs));
    for i=1:numel(configs)
        s = configs(i);
        s = replace(s, "MI_vs_VMI_", "M/V ");
        s = replace(s, "VMI_vs_REAL_", "V/R ");
        s = replace(s, "Left_vs_Right_", "L/R ");
        s = replace(s, "MI_vs_REAL_", "M/R ");
        s = replace(s, "early_total", "early tot");
        s = replace(s, "early_mu", "early mu");
        s = replace(s, "late_total", "late tot");
        s = replace(s, "late_mu", "late mu");
        names(i) = s;
    end
end
