clear; clc;
fig_dir = '/Users/yuwan/code/eeg/derivatives/eeglab/logs/auto80_vs_auto90_compare/extra_ic_review_figures';
files = dir(fullfile(fig_dir, '*_review.png'));
[~, idx] = sort({files.name}); files = files(idx);
cols = 2;
rows = ceil(numel(files)/cols);
imgs = cell(numel(files),1);
maxh = 0; maxw = 0;
for i = 1:numel(files)
    img = imread(fullfile(fig_dir, files(i).name));
    imgs{i} = img;
    maxh = max(maxh, size(img,1));
    maxw = max(maxw, size(img,2));
end
sheet = uint8(255 * ones(rows*maxh, cols*maxw, 3));
for i = 1:numel(files)
    r = floor((i-1)/cols) + 1;
    c = mod(i-1, cols) + 1;
    img = imgs{i};
    h = size(img,1); w = size(img,2);
    y = (r-1)*maxh + 1;
    x = (c-1)*maxw + 1;
    sheet(y:y+h-1, x:x+w-1, :) = img(:,:,1:3);
end
out = fullfile(fig_dir, 'extra_ic_review_contact_sheet.png');
imwrite(sheet, out);
fprintf('Wrote %s\n', out);
