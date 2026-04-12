%% Residual analysis for AICc/BIC Gaussian-residual assumption
% Author: Hobbani
% Date: 02.04.2026
clear; clc; close all;

%% ---------- Plot cosmetics ----------
title_fntsz  = 18;
legend_fntsz = 17;
label_fntsz  = 16;
ticks_fntsz  = 16;
applyCosmetics = @(ax) set(ax, 'FontSize', ticks_fntsz);

%% ---------- Load saved sweep ----------
S = load('../0_1_Measurements_Nested/nested_nmpc_nn_1layer_tf_sweep.mat');

% Load dataset
D = load('../0_1_Measurements_Nested/nested_nmpc_training_norm.mat', 'Xn', 'Y');
Xtrn = D.Xn.';  
Ytrg = D.Y.';   

sizes = S.sizes;
tfs   = S.tfs;
RMSE  = S.RMSE;
R2    = S.R2;
models = S.models;
trs    = S.trs;

%% ---------- Recover selected best model ----------
[rmse_min_per_tf, idx_size_per_tf] = min(RMSE.val, [], 1, 'omitnan');
[rmse_best, idx_tf] = min(rmse_min_per_tf, [], 2, 'omitnan');

if isnan(rmse_best)
    error('No valid trained model found in nested_nmpc_nn_1layer_tf_sweep.mat');
end

i_best_tf   = idx_tf;
i_best_size = idx_size_per_tf(i_best_tf);

best.size = sizes(i_best_size);
best.tf   = tfs{i_best_tf};
best.net  = models{i_best_size, i_best_tf};
best.tr   = trs{i_best_size, i_best_tf};

if isempty(best.net) || isempty(best.tr)
    error('Best model or training record is empty.');
end

fprintf('Best model for residual analysis: size=%d, tf=%s\n', best.size, best.tf);
fprintf('Validation RMSE = %.4g, Validation R^2 = %.4f\n', ...
    RMSE.val(i_best_size, i_best_tf), R2.val(i_best_size, i_best_tf));

%% ---------- Validation residuals ----------
Yhat = best.net(Xtrn);

N = size(Ytrg,2);
valInd = best.tr.valInd(:).';
valInd = valInd(valInd >= 1 & valInd <= N);

if isempty(valInd)
    error('Validation indices are empty.');
end

% Residuals = measured - predicted
resL = Ytrg(1,valInd) - Yhat(1,valInd);   % left chain velocity residual
resR = Ytrg(2,valInd) - Yhat(2,valInd);   % right chain velocity residual

% Standardized residuals
zL = (resL - mean(resL)) ./ std(resL);
zR = (resR - mean(resR)) ./ std(resR);

%% ---------- Basic statistics ----------
fprintf('\nResidual statistics on validation set:\n');
fprintf('Left output : mean = %.4e, std = %.4e, skewness = %.4f, kurtosis = %.4f\n', ...
    mean(resL), std(resL), skewness(resL), kurtosis(resL));
fprintf('Right output: mean = %.4e, std = %.4e, skewness = %.4f, kurtosis = %.4f\n', ...
    mean(resR), std(resR), skewness(resR), kurtosis(resR));

%% ---------- Figure ----------
figure('Color', 'w', 'Position', [50 50 2500 1200]);
xlim_range = [-4 4];

% =========================
% (1) Histogram + Gaussian fit (Left)
% =========================
subplot(2,2,1); hold on; grid minor; % box on;
histogram(zL, 'Normalization','pdf', 'NumBins',25, 'BinWidth',0.4, 'FaceAlpha',0.8);

xg = linspace(min(zL)-0.5, max(zL)+0.5, 400);
yg = normpdf(xg, 0, 1); xlim(xlim_range);
plot(xg, yg, 'k--', 'LineWidth', 2);

xlabel('Standardized residual [-]','FontSize',label_fntsz);
ylabel('Probability density [-]','FontSize',label_fntsz);
title(sprintf('Left chain validation residuals'), ...
    'FontSize',title_fntsz);

txtL = sprintf(['\\mu = %.2e\n' ...
                '\\sigma = %.2e\n' ...
                'skew = %.3f\n' ...
                'kurt = %.3f'], ...
                mean(resL), std(resL), skewness(resL), kurtosis(resL));

text(0.68, 0.95, txtL, ...
    'Units','normalized', ...
    'HorizontalAlignment','left', ...
    'VerticalAlignment','top', ...
    'BackgroundColor','w', ...
    'EdgeColor',[0.6 0.6 0.6], ...
    'Margin',6, ...
    'FontSize',16);

legend({'Validation residuals','N(0,1)'}, ...
    'Location','northwest', 'FontSize',legend_fntsz-2);
applyCosmetics(gca);

% =========================
% (2) Q-Q plot (Left)
% =========================
subplot(2,2,2); hold on; grid minor; % box on;
hl = qqplot(zL);
set(hl(1), 'Marker', 'x', ...
          'MarkerSize', 10, ...
          'LineWidth', 1.2);
set(hl(2), 'LineWidth', 2);
set(hl(3), 'LineWidth', 2);
title('Left chain: Normal Q-Q plot', ...
    'FontSize',title_fntsz);
xlabel('Theoretical quantiles [-]','FontSize',label_fntsz);
ylabel('Sample quantiles [-]','FontSize',label_fntsz);
applyCosmetics(gca); xlim(xlim_range);

% =========================
% (3) Histogram + Gaussian fit (Right)
% =========================
subplot(2,2,3); hold on; grid minor; % box on;
histogram(zR, 'Normalization','pdf', 'NumBins',25, 'BinWidth',0.4, 'FaceAlpha',0.8);

xg = linspace(min(zR)-0.5, max(zR)+0.5, 400);
yg = normpdf(xg, 0, 1);
plot(xg, yg, 'k--', 'LineWidth', 2); xlim(xlim_range);

xlabel('Standardized residual [-]','FontSize',label_fntsz);
ylabel('Probability density [-]','FontSize',label_fntsz);
title(sprintf('Right chain validation residuals'), ...
    'FontSize',title_fntsz);

txtR = sprintf(['\\mu = %.2e\n' ...
                '\\sigma = %.2e\n' ...
                'skew = %.3f\n' ...
                'kurt = %.3f'], ...
                mean(resR), std(resR), skewness(resR), kurtosis(resR));

text(0.68, 0.95, txtR, ...
    'Units','normalized', ...
    'HorizontalAlignment','left', ...
    'VerticalAlignment','top', ...
    'BackgroundColor','w', ...
    'EdgeColor',[0.6 0.6 0.6], ...
    'Margin',6, ...
    'FontSize',16);

legend({'Validation residuals','N(0,1)'}, ...
    'Location','northwest', 'FontSize',legend_fntsz-2);
applyCosmetics(gca);

% =========================
% (4) Q-Q plot (Right)
% =========================
subplot(2,2,4); hold on; grid minor; % box on;
hr = qqplot(zR);
set(hr(1), 'Marker', 'x', ...
          'MarkerSize', 10, ...
          'LineWidth', 1.2);
set(hr(2), 'LineWidth', 2);
set(hr(3), 'LineWidth', 2);
title('Right chain: Normal Q-Q plot', ...
    'FontSize',title_fntsz);
xlabel('Theoretical quantiles [-]','FontSize',label_fntsz);
ylabel('Sample quantiles [-]','FontSize',label_fntsz);
applyCosmetics(gca); xlim(xlim_range);

figName = 'residual_analysis_aicc_bic';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);