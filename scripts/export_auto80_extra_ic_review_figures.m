% Export quick review figures for ICs removed by Auto80 but kept by Auto90.
% Output: logs/auto80_vs_auto90_compare/extra_ic_review_figures/*.png

clear; clc;
project_dir = '/Users/yuwan/code/eeg';
eeglab_dir  = '/Users/yuwan/Documents/MATLAB/eeglab';
root = fullfile(project_dir, 'derivatives', 'eeglab');
log_dir = fullfile(root, 'logs');
iclabel_dir = fullfile(root, '03_iclabel_auto80');
compare_dir = fullfile(log_dir, 'auto80_vs_auto90_compare');
out_dir = fullfile(compare_dir, 'extra_ic_review_figures');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

addpath(eeglab_dir);
[ALLEEG, EEG, CURRENTSET, ALLCOM] = eeglab('nogui'); %#ok<ASGLU>

prob_table = readtable(fullfile(compare_dir, 'extra_removed_iclabel_probabilities.csv'));
fig_index_path = fullfile(out_dir, 'figure_index.csv');
fid = fopen(fig_index_path, 'w');
fprintf(fid, 'subject,component,Brain,Muscle,Eye,Heart,LineNoise,ChannelNoise,Other,figure\n');

for i = 1:height(prob_table)
    subj = char(prob_table.subject(i));
    comp = prob_table.component(i);
    fprintf('[%d/%d] %s IC%d\n', i, height(prob_table), subj, comp);

    EEG = pop_loadset('filename', [subj '_iclabel.set'], 'filepath', iclabel_dir);
    EEG = eeg_checkset(EEG);

    probs = [prob_table.Brain(i), prob_table.Muscle(i), prob_table.Eye(i), prob_table.Heart(i), ...
             prob_table.LineNoise(i), prob_table.ChannelNoise(i), prob_table.Other(i)];
    labels = {'Brain','Muscle','Eye','Heart','LineNoise','ChanNoise','Other'};

    % Compute ICA activation for the target component from continuous data.
    try
        data2d = double(reshape(EEG.data, EEG.nbchan, []));
        W = double(EEG.icaweights) * double(EEG.icasphere);
        ts = W(comp,:) * data2d;
        fs = EEG.srate;
        [freq, psd_db] = local_psd(ts, fs, 40);
    catch ME
        warning('PSD failed for %s IC%d: %s', subj, comp, ME.message);
        freq = nan; psd_db = nan;
    end

    h = figure('Visible', 'off', 'Color', 'w', 'Position', [100 100 1300 430]);
    tiledlayout(1,3, 'Padding', 'compact', 'TileSpacing', 'compact');

    nexttile;
    try
        topoplot(EEG.icawinv(:,comp), EEG.chanlocs, 'electrodes', 'on');
        title(sprintf('%s IC%d topo', subj, comp), 'Interpreter', 'none');
        colorbar;
    catch ME
        text(0.1, 0.5, sprintf('topoplot failed: %s', ME.message), 'Interpreter', 'none'); axis off;
    end

    nexttile;
    bar(probs);
    set(gca, 'XTick', 1:numel(labels), 'XTickLabel', labels, 'XTickLabelRotation', 45);
    ylim([0 1]); grid on;
    title('ICLabel probabilities');

    nexttile;
    if all(~isnan(freq))
        plot(freq, psd_db, 'LineWidth', 1.2); grid on; xlim([1 40]);
        xlabel('Hz'); ylabel('PSD dB'); title('IC activation spectrum');
    else
        text(0.1, 0.5, 'PSD unavailable'); axis off;
    end

    fig_file = sprintf('%s_IC%02d_review.png', subj, comp);
    exportgraphics(h, fullfile(out_dir, fig_file), 'Resolution', 160);
    close(h);

    fprintf(fid, '%s,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n', subj, comp, probs(1), probs(2), probs(3), probs(4), probs(5), probs(6), probs(7), fig_file);
end

fclose(fid);
fprintf('Wrote IC review figures to %s\n', out_dir);

function [freq, psd_db] = local_psd(x, fs, max_freq)
    x = double(x(:));
    x = x - mean(x, 'omitnan');
    nwin = min(numel(x), round(2 * fs));
    if nwin < 128
        nwin = min(numel(x), 128);
    end
    step = max(1, floor(nwin / 2));
    nfft = 2^nextpow2(nwin);
    starts = 1:step:(numel(x)-nwin+1);
    if isempty(starts)
        starts = 1; nwin = numel(x); nfft = 2^nextpow2(max(nwin, 128));
    end
    % Manual Hann window to avoid Signal Processing Toolbox dependency.
    if nwin == 1
        win = 1;
    else
        win = 0.5 - 0.5*cos(2*pi*(0:nwin-1)'/(nwin-1));
    end
    acc = zeros(nfft/2+1, 1);
    nseg = 0;
    for s = starts
        seg = x(s:s+nwin-1) .* win;
        X = fft(seg, nfft);
        p = abs(X(1:nfft/2+1)).^2 / (fs * sum(win.^2));
        acc = acc + p;
        nseg = nseg + 1;
    end
    psd = acc / max(nseg, 1);
    freq = (0:nfft/2)' * fs / nfft;
    keep = freq <= max_freq;
    freq = freq(keep);
    psd_db = 10*log10(psd(keep) + eps);
end
