%% Redraw Supplementary Figs. 1-3 and Main Figs. 3 & 8 natively in MATLAB
%  Strict npj Heritage Science Technical Check compliance:
%   - Multi-panel labels strictly "a)", "b)", "c)" (no parentheses "(a)")
%   - No figure title / number or legend paragraph inside image files
%   - Clean vector PDF export via exportgraphics

clear; clc; close all;

matPath = 'C:\Users\and\.gemini\antigravity\brain\15b9c369-5554-4647-827b-788a64cc8c2f\scratch\matlab_tc_plots\supp_data.mat';
revDir  = 'C:\Users\and\.gemini\antigravity\scratch\lr-restormer-npj-revision1';
indDir  = fullfile(revDir, 'individual_figures');
if ~exist(indDir, 'dir'), mkdir(indDir); end

D = load(matPath);

set(groot, ...
    'defaultFigureColor', 'w', ...
    'defaultAxesColor', 'w', ...
    'defaultLegendColor', 'w', ...
    'defaultLegendTextColor', [0.12 0.12 0.12], ...
    'defaultLegendEdgeColor', [0.72 0.72 0.72], ...
    'defaultAxesFontName', 'Arial', ...
    'defaultAxesFontSize', 10, ...
    'defaultAxesLineWidth', 0.8, ...
    'defaultAxesXColor', [0.15 0.15 0.15], ...
    'defaultAxesYColor', [0.15 0.15 0.15], ...
    'defaultTextColor', [0.10 0.10 0.10], ...
    'defaultTextFontName', 'Arial');

cBlue   = [0.00 0.45 0.70];
cOrange = [0.84 0.37 0.00];
cGreen  = [0.00 0.62 0.45];
cAmber  = [0.90 0.62 0.00];
cSky    = [0.34 0.71 0.91];
cPink   = [0.80 0.47 0.65];
cDark   = [0.25 0.25 0.25];
cRest   = [0.13 0.40 0.65];
cLR     = [0.80 0.35 0.14];
cFull   = [0.16 0.55 0.30];
cCl     = [0.52 0.20 0.56];

%% ========================================================================
%  1. supp_fig1_early_divergence.pdf (Supplementary Fig. 3: a), b), c))
% =========================================================================
f = figure('Visible','off','Units','pixels','Position',[100 100 1320 400]);
f.Theme = 'light';
tl = tiledlayout(1,3,'TileSpacing','compact','Padding','compact');

% Panel a)
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.18;
yline(1.0, ':', 'Color', [0.35 0.35 0.35], 'LineWidth', 1.1);
p1 = plot(D.ed_steps, D.ed_id_ratio, '-o', 'Color', cBlue, 'LineWidth', 2.0, ...
    'MarkerSize', 5.5, 'MarkerFaceColor', cBlue);
p2 = plot(D.ed_steps, D.ed_rd_ratio, '--s', 'Color', cOrange, 'LineWidth', 2.0, ...
    'MarkerSize', 5.5, 'MarkerFaceColor', cOrange);
xlim([-30 1030]); ylim([-0.05 1.25]);
xlabel('Training step','FontSize',10.5);
ylabel('Mean L2 ratio across 20 LR-GDFN blocks','FontSize',10.5);
title('a) Parallel branch energy ratio','FontWeight','bold','FontSize',11,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend([p1 p2], {'Identity init','Random init'}, 'Location','southeast','FontSize',9,'Box','on');

% Panel b)
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.18;
p1 = plot(D.ed_steps, D.ed_id_fro, '-o', 'Color', cBlue, 'LineWidth', 2.0, ...
    'MarkerSize', 5.5, 'MarkerFaceColor', cBlue);
p2 = plot(D.ed_steps, D.ed_rd_fro, '--s', 'Color', cOrange, 'LineWidth', 2.0, ...
    'MarkerSize', 5.5, 'MarkerFaceColor', cOrange);
text(210, 8.2, sprintf('Step 0:\nIdentity = 0.00\nRandom = 19.88'), ...
    'FontSize', 8.5, 'Color', [0.12 0.12 0.12], 'BackgroundColor', 'w', 'EdgeColor', [0.75 0.75 0.75], 'Margin', 4);
plot([200 10], [6.1 0.3], '-', 'Color', cBlue, 'LineWidth', 1.0);
xlim([-30 1030]); ylim([-0.8 22.0]);
xlabel('Training step','FontSize',10.5);
ylabel('Mean ||\delta_W||_F across 20 blocks','FontSize',10.5,'Interpreter','tex');
title('b) Projection weight Frobenius norm','FontWeight','bold','FontSize',11,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend([p1 p2], {'Identity init','Random init'}, 'Location','east','FontSize',9,'Box','on');

% Panel c)
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.18;
p1 = plot(D.ed_val_steps, D.ed_base_psnr, '-^', 'Color', cDark, 'LineWidth', 1.8, ...
    'MarkerSize', 6, 'MarkerFaceColor', cDark);
p2 = plot(D.ed_val_steps, D.ed_id_psnr, '-o', 'Color', cBlue, 'LineWidth', 2.1, ...
    'MarkerSize', 6, 'MarkerFaceColor', cBlue);
p3 = plot(D.ed_val_steps, D.ed_rd_psnr, '--s', 'Color', cOrange, 'LineWidth', 1.8, ...
    'MarkerSize', 5.5, 'MarkerFaceColor', cOrange);
text(500, 22.84, sprintf('+0.57 dB\n@ step 500'), 'Color', cBlue, ...
    'FontWeight','bold', 'FontSize', 9, 'HorizontalAlignment','center');
quiver(500, 22.70, 0, -0.32, 0, 'Color', cBlue, 'LineWidth', 1.2, 'MaxHeadSize', 0.6);
xticks([200 500 1000]); xlim([160 1040]); ylim([21.35 23.35]);
xlabel('Training step','FontSize',10.5);
ylabel('Validation PSNR (dB)','FontSize',10.5);
title('c) Early validation PSNR (N = 2,464)','FontWeight','bold','FontSize',11,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend([p1 p2 p3], {'Restormer (base)','LR-Restormer (Identity init)','LR-Restormer (Random init)'}, ...
    'Location','southeast','FontSize',8.5,'Box','on');

exportgraphics(f, fullfile(revDir,'supp_fig1_early_divergence.pdf'), 'ContentType','vector','BackgroundColor','white');
close(f);
fprintf('Exported supp_fig1_early_divergence.pdf\n');

%% ========================================================================
%  2. supp_fig2_threshold_sweep.pdf (Supplementary Fig. 1: a), b))
% =========================================================================
f = figure('Visible','off','Units','pixels','Position',[100 100 1200 430]);
f.Theme = 'light';
tl = tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

cfgLabels = {'LR-Restormer (\lambda = 0.10)', 'LR-Restormer (\lambda = 0.05)', ...
             'Full-skeleton (\lambda = 0.10)', 'LR-Restormer (\lambda = 0.02)', ...
             'Projection-only (L1)', 'soft-clDice (\lambda = 0.10)'};
cfgCols   = {cBlue, cGreen, cAmber, cSky, cDark, cPink};
cfgLS     = {'-', '-', '--', '-', ':', '-.'};
cfgMk     = {'o', '^', 'd', 'v', 's', 'x'};
cfgLW     = [2.2, 1.8, 1.8, 1.7, 1.7, 2.0];

% Panel a)
ax = nexttile([1 1]); hold on; grid on; box on;
ax.GridAlpha = 0.18;
xline(35, '--', 'Color', [0.45 0.45 0.45], 'LineWidth', 1.1);
text(34.3, 84.0, 'Default t = 35', 'HorizontalAlignment','right', 'FontSize', 9, 'Color', [0.3 0.3 0.3]);
hs = gobjects(6,1);
for ci = 1:6
    hs(ci) = errorbar(D.th_offsets, D.th_means(ci,:), D.th_stds(ci,:), ...
        'Color', cfgCols{ci}, 'LineStyle', cfgLS{ci}, 'Marker', cfgMk{ci}, ...
        'LineWidth', cfgLW(ci), 'MarkerSize', 4.8, 'MarkerFaceColor', cfgCols{ci}, ...
        'CapSize', 2.8);
end
xlim([19 51]); ylim([60.5 85.5]);
xticks(20:5:50);
xlabel('Binarization threshold offset t (gray levels below median)','FontSize',10.5);
ylabel('Missing-skeleton coverage C (%)','FontSize',10.5);
title('a) Coverage across 13 thresholds','FontWeight','bold','FontSize',11,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend(hs, cfgLabels, 'Location','southeast','FontSize',8.2,'Interpreter','tex','Box','on');

% Panel b)
ax = nexttile([1 1]); hold on; grid on; box on;
ax.GridAlpha = 0.18;
b = bar(1:6, D.th_spans, 0.62, 'EdgeColor', [0.2 0.2 0.2], 'LineWidth', 0.7);
b.FaceColor = 'flat';
for ci = 1:6
    b.CData(ci,:) = cfgCols{ci};
    text(ci, D.th_spans(ci) + 0.5, sprintf('%.2f pp\n(%+.3f/g)', D.th_spans(ci), D.th_slopes(ci)), ...
        'HorizontalAlignment','center', 'VerticalAlignment','bottom', 'FontSize', 8.0, 'Color', [0.12 0.12 0.12]);
end
xlim([0.4 6.6]); ylim([0 24.8]);
xticks(1:6);
xticklabels({'LR (0.10)','LR (0.05)','Full-skel.','LR (0.02)','Proj.-only','soft-clDice'});
xtickangle(0);
ylabel('Total coverage span (pp)','FontSize',10.5);
title('b) Sensitivity span (max C - min C)','FontWeight','bold','FontSize',11,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);

exportgraphics(f, fullfile(revDir,'supp_fig2_threshold_sweep.pdf'), 'ContentType','vector','BackgroundColor','white');
close(f);
fprintf('Exported supp_fig2_threshold_sweep.pdf\n');

%% ========================================================================
%  3. supp_fig3_feature_maps.pdf (Supplementary Fig. 2: a), b))
% =========================================================================
f = figure('Visible','off','Units','pixels','Position',[100 100 1320 500]);
f.Theme = 'light';

% Left: 2x4 glyph and E3 residual activation maps (Panel a))
rowTitles = {'Test 0088', 'Test 0765'};
colTitles = {'Degraded input', 'Target + M', 'Proj.-only E3', 'LR-GDFN E3'};
inps = {D.fm_inp_88, D.fm_inp_765};
tgts = {D.fm_tgt_88, D.fm_tgt_765};
mss  = {D.fm_ms_88,  D.fm_ms_765};
prjs = {D.fm_proj_88, D.fm_proj_765};
lrs  = {D.fm_lr_88,   D.fm_lr_765};

% Build inferno-like perceptually uniform colormap natively
inferno_pts = [0.00 0.00 0.01; 0.16 0.04 0.33; 0.40 0.08 0.43; 0.63 0.17 0.38; 0.85 0.33 0.22; 0.97 0.60 0.06; 0.99 0.99 0.64];
cmapInf = interp1(linspace(0,1,size(inferno_pts,1)), inferno_pts, linspace(0,1,256));

x0 = 0.03; wImg = 0.160; gapX = 0.012;
yRows = [0.51, 0.08]; hImg = 0.36;

annotation('textbox', [0.025 0.915 0.68 0.055], 'String', 'a) Representative broken test glyphs and E3 residual activation maps', ...
    'EdgeColor','none', 'Color', [0.10 0.10 0.10], 'FontWeight','bold', 'FontSize', 11, 'FontName','Arial', 'VerticalAlignment','bottom');

for r = 1:2
    for c = 1:4
        pos = [x0 + (c-1)*(wImg+gapX), yRows(r), wImg, hImg];
        ax = axes(f, 'Position', pos);
        if c == 1
            imshow(uint8(inps{r}));
        elseif c == 2
            g = repmat(double(tgts{r})/255, [1 1 3]);
            m = logical(mss{r});
            ch1 = g(:,:,1); ch2 = g(:,:,2); ch3 = g(:,:,3);
            ch1(m) = 1.00; ch2(m) = 0.65; ch3(m) = 0.00;
            imshow(cat(3,ch1,ch2,ch3));
        elseif c == 3
            idx = max(1, min(256, round(prjs{r}*255)+1));
            rgb = ind2rgb(idx, cmapInf);
            m = logical(mss{r});
            ch1 = rgb(:,:,1); ch2 = rgb(:,:,2); ch3 = rgb(:,:,3);
            ch1(m) = 0.10; ch2(m) = 0.92; ch3(m) = 1.00;
            imshow(cat(3,ch1,ch2,ch3));
        else
            idx = max(1, min(256, round(lrs{r}*255)+1));
            rgb = ind2rgb(idx, cmapInf);
            m = logical(mss{r});
            ch1 = rgb(:,:,1); ch2 = rgb(:,:,2); ch3 = rgb(:,:,3);
            ch1(m) = 0.10; ch2(m) = 0.92; ch3(m) = 1.00;
            imshow(cat(3,ch1,ch2,ch3));
        end
        axis image off;
        if r == 1
            title(colTitles{c}, 'FontSize', 9.5, 'FontWeight', 'normal');
        end
        if c == 1
            text(-0.06, 0.5, rowTitles{r}, 'Units','normalized', 'Rotation', 90, ...
                'HorizontalAlignment','center', 'FontSize', 9.5, 'FontWeight','bold');
        end
    end
end

% Right: Grouped bar chart (Panel b))
ax = axes(f, 'Position', [0.765 0.14 0.21 0.72]); hold on; grid on; box on;
ax.GridAlpha = 0.18;
yline(1.0, '--', 'Color', cOrange, 'LineWidth', 1.3);
Y = [D.fm_proj_3s(:), D.fm_lr_3s(:)];
hb = bar(1:3, Y, 0.78);
hb(1).FaceColor = [0.42 0.42 0.42];
hb(2).FaceColor = cBlue;
deltas = D.fm_lr_3s(:) - D.fm_proj_3s(:);
for j = 1:3
    topY = max(Y(j,:)) + 0.008;
    text(j, topY, sprintf('+%.3f\n(p < 10^{-100})', deltas(j)), ...
        'HorizontalAlignment','center', 'VerticalAlignment','bottom', ...
        'FontSize', 7.8, 'FontWeight','bold', 'Color', cBlue, 'Interpreter','tex');
end
xticks(1:3); xticklabels({'E2','E3','Latent'});
xlim([0.45 3.55]); ylim([0.88 1.11]);
ylabel('Fracture / background energy ratio','FontSize',10);
title('b) 3-px energy ratio (3 seeds)','FontWeight','bold','FontSize',11,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend({'Proj.-only (L1)','LR-Restormer (0.10)','Parity (1.0)'}, 'Location','southwest', 'FontSize', 7.8, 'Box','on');
% Reorder legend handles properly
legH = [hb(1), hb(2), findobj(ax,'Type','ConstantLine')];
legend(legH, {'Proj.-only (L1)','LR-Restormer (0.10)','Background parity (1.0)'}, ...
    'Location','southwest','FontSize',7.8,'Box','on');

exportgraphics(f, fullfile(revDir,'supp_fig3_feature_maps.pdf'), 'ContentType','vector','BackgroundColor','white');
close(f);
fprintf('Exported supp_fig3_feature_maps.pdf\n');

%% ========================================================================
%  4. Figure_3.pdf (Main Fig. 3: a), b))
% =========================================================================
f = figure('Visible','off','Units','pixels','Position',[100 100 580 760]);
f.Theme = 'light';
tl = tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

% Panel a)
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.16;
h1 = errorbar(D.f3_steps, D.f3_rest_mean, D.f3_rest_std, '-o', ...
    'Color', cRest, 'LineWidth', 1.8, 'MarkerSize', 4.5, 'MarkerFaceColor', cRest, 'CapSize', 3.5);
h2 = errorbar(D.f3_steps, D.f3_lr_mean, D.f3_lr_std, '-o', ...
    'Color', cLR, 'LineWidth', 1.8, 'MarkerSize', 4.5, 'MarkerFaceColor', cLR, 'CapSize', 3.5);
xlim([0 12200]); ylim([22 29]);
xticks(0:2000:12000);
xlabel('Training updates','FontSize',11);
ylabel('Validation PSNR (dB)','FontSize',11);
title('a) Validation trajectories','FontWeight','bold','FontSize',12,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend([h1 h2], {'Restormer','LR-Restormer'}, 'Location','southeast','FontSize',9.5,'Box','on');

% Panel b)
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.16;
for j = 1:3
    plot([1 2], [D.f3_rest_test(j), D.f3_lr_test(j)], '-', 'Color', [0.55 0.59 0.62], 'LineWidth', 1.4);
end
scatter(ones(3,1), D.f3_rest_test, 62, cRest, 'filled');
scatter(ones(3,1)*2, D.f3_lr_test, 62, cLR, 'filled');
for j = 1:3
    diffVal = D.f3_lr_test(j) - D.f3_rest_test(j);
    text(2.06, D.f3_lr_test(j), sprintf('+%.3f', diffVal), 'FontSize', 10, 'VerticalAlignment','middle');
end
xlim([0.6 2.55]); ylim([28.05 28.42]);
xticks([1 2]); xticklabels({'Restormer','LR-Restormer'});
ylabel('Independent-test PSNR (dB)','FontSize',11);
title('b) Three paired seeds','FontWeight','bold','FontSize',12,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);

exportgraphics(f, fullfile(indDir,'Figure_3.pdf'), 'ContentType','vector','BackgroundColor','white');
close(f);
fprintf('Exported Figure_3.pdf\n');

%% ========================================================================
%  5. Figure_8.pdf (Main Fig. 8: a), b))
% =========================================================================
f = figure('Visible','off','Units','pixels','Position',[100 100 1060 440]);
f.Theme = 'light';
tl = tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

% Panel a): Coverage vs. boundary precision
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.14;
hLR = plot([70.390 73.240 75.729], [92.900 92.303 91.710], '-o', ...
    'Color', cLR, 'LineWidth', 2.0, 'MarkerSize', 6.5, 'MarkerFaceColor', cLR);
hLRStar = scatter(75.729, 91.710, 170, cLR, 'pentagram', 'filled', 'MarkerEdgeColor', [0.45 0.18 0.05], 'LineWidth', 0.8);
hRest = plot([70.426 75.507], [92.706 91.682], '--s', ...
    'Color', cRest, 'LineWidth', 1.8, 'MarkerSize', 6.5, 'MarkerFaceColor', 'w');
hFull = scatter(72.962, 92.328, 75, cFull, 'd', 'filled');
hCl   = scatter(78.908, 87.663, 95, cCl, '^', 'filled');

text(70.10, 93.30, '\lambda = 0', 'Color', cLR, 'FontSize', 9, 'Interpreter','tex');
text(72.55, 91.90, '\lambda = 0.05', 'Color', cLR, 'FontSize', 9, 'Interpreter','tex');
text(76.10, 92.05, '\lambda = 0.10', 'Color', cLR, 'FontSize', 9, 'FontWeight','bold', 'Interpreter','tex');
text(70.40, 92.22, 'Rest \lambda = 0', 'Color', cRest, 'FontSize', 8.8, 'Interpreter','tex');
text(74.10, 91.15, 'Rest \lambda = 0.10', 'Color', cRest, 'FontSize', 8.8, 'Interpreter','tex');
text(72.96, 92.78, 'Full skeleton', 'Color', cFull, 'FontSize', 8.8, 'HorizontalAlignment','center');
text(78.25, 88.22, 'soft-clDice', 'Color', cCl, 'FontSize', 9, 'HorizontalAlignment','center');

xlim([69.8 80.1]); ylim([86.9 93.75]);
xlabel('Missing-skeleton coverage C (%)','FontSize',11);
ylabel('3-px neighborhood precision (%)','FontSize',11);
title('a) Coverage vs. boundary precision','FontWeight','bold','FontSize',11.5,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);
legend([hLR hLRStar hRest hFull hCl], ...
    {'LR-Restormer (\lambda sweep)', 'LR-Restormer (\lambda = 0.10, Ours)', ...
     'Restormer (\lambda sweep)', 'Full skeleton (\lambda = 0.10)', 'soft-clDice (\lambda = 0.10)'}, ...
    'Location','southwest','FontSize',8.5,'Interpreter','tex','Box','on');

% Panel b): Coverage vs. whole-image PSNR
ax = nexttile; hold on; grid on; box on;
ax.GridAlpha = 0.14;
plot([70.390 71.973 73.240 75.729], [28.3220 28.3571 28.3320 28.3485], '-o', ...
    'Color', cLR, 'LineWidth', 2.0, 'MarkerSize', 6.5, 'MarkerFaceColor', cLR);
scatter(75.729, 28.3485, 170, cLR, 'pentagram', 'filled', 'MarkerEdgeColor', [0.45 0.18 0.05], 'LineWidth', 0.8);
plot([70.426 73.651 75.507], [28.0596 28.1243 28.1275], '--s', ...
    'Color', cRest, 'LineWidth', 1.8, 'MarkerSize', 6.5, 'MarkerFaceColor', 'w');
scatter(72.962, 28.3632, 75, cFull, 'd', 'filled');
scatter(78.908, 27.8894, 95, cCl, '^', 'filled');

% +0.22 dB vertical bracket
plot([76.22 76.22], [28.1275 28.3485], '-', 'Color', cDark, 'LineWidth', 1.1);
plot([76.10 76.34], [28.1275 28.1275], '-', 'Color', cDark, 'LineWidth', 1.1);
plot([76.10 76.34], [28.3485 28.3485], '-', 'Color', cDark, 'LineWidth', 1.1);
text(76.42, 28.238, '+0.22 dB', 'Color', cDark, 'FontSize', 9, 'VerticalAlignment','middle');

text(70.05, 28.275, '\lambda = 0', 'Color', cLR, 'FontSize', 8.8, 'Interpreter','tex');
text(71.15, 28.395, '\lambda = 0.02', 'Color', cLR, 'FontSize', 8.8, 'Interpreter','tex');
text(72.80, 28.282, '\lambda = 0.05', 'Color', cLR, 'FontSize', 8.8, 'Interpreter','tex');
text(75.85, 28.395, '\lambda = 0.10', 'Color', cLR, 'FontSize', 9, 'FontWeight','bold', 'Interpreter','tex');
text(70.10, 28.012, '\lambda = 0', 'Color', cRest, 'FontSize', 8.8, 'Interpreter','tex');
text(73.10, 28.075, '\lambda = 0.05', 'Color', cRest, 'FontSize', 8.8, 'Interpreter','tex');
text(74.95, 28.075, '\lambda = 0.10', 'Color', cRest, 'FontSize', 8.8, 'Interpreter','tex');
text(73.05, 28.405, 'Full skeleton', 'Color', cFull, 'FontSize', 8.8, 'HorizontalAlignment','center');
text(78.30, 27.940, 'soft-clDice', 'Color', cCl, 'FontSize', 9, 'HorizontalAlignment','center');

xlim([69.8 80.1]); ylim([27.83 28.46]);
xlabel('Missing-skeleton coverage C (%)','FontSize',11);
ylabel('Independent-test PSNR (dB)','FontSize',11);
title('b) Coverage vs. whole-image PSNR','FontWeight','bold','FontSize',11.5,'HorizontalAlignment','left','Units','normalized','Position',[0 1.03 0]);

exportgraphics(f, fullfile(indDir,'Figure_8.pdf'), 'ContentType','vector','BackgroundColor','white');
close(f);
fprintf('Exported Figure_8.pdf\n');
fprintf('ALL MATLAB PLOTS COMPLETED SUCCESSFULLY!\n');
