%% Analyze 1-LAYER sweep with AICc/BIC (normalized) and combined criterion
% Loads sweep .mat, computes AICc/BIC per (size, tf), normalizes to [0,1],
% builds combined criterion C_alpha, and makes 3D & summary plots
% Author: Hobbani
% Date: 01.04.2026

clear; clc; close all;

%% ----------------- User settings -----------------
matfile = 'terminal_nmpc_nn_1layer_tf_sweep.mat';
alpha   = 0.5;   % weight for combined criterion: C = alpha*AICc_norm + (1-alpha)*BIC_norm
saveFigs = true; 
outdir = 'fig_info_criteria';
title_fntsz = 18; legend_fntsz = 14; label_fntsz = 16; ticks_fntsz = 14;

%% ----------------- Helpers -----------------------
applyCosmetics = @(ax) set(ax, 'FontSize', ticks_fntsz);

norm01 = @(X) (X - nanmin(X,[],'all')) ./ max(eps, (nanmax(X,[],'all') - nanmin(X,[],'all')));

%% ----------------- Load sweep ---------------------
load(matfile, 'sizes','tfs','RMSE','R2','models','trs','best','scaler','input_keys','target_keys','trainTime');

% Sanity
nS = numel(sizes); nT = numel(tfs);
assert(isequal(size(RMSE.val), [nS nT]), 'Unexpected size of RMSE.val');

% Dimensions
Din  = size(models{find(~cellfun(@isempty,models),1)},1);
if exist('best','var') && ~isempty(best) && isfield(best,'net') && ~isempty(best.net)
    Din  = size(best.net.IW{1},2);
    Dout = size(best.net.LW{2,1},1);
else
    ii = find(~cellfun(@isempty,models),1);
    net0 = models{ii};
    Din  = size(net0.IW{1},2);
    Dout = size(net0.LW{2,1},1);
end

%% ----------------- Compute k, n, AICc, BIC -----------------
Kmat   = nan(nS, nT);   % parameter count
Nval   = nan(nS, nT); 
AICc   = nan(nS, nT);
BIC    = nan(nS, nT);
AIC    = nan(nS, nT);  

for isz = 1:nS
    H = sizes(isz);
    k = count_params_1layer(Din, H, Dout);
    for itf = 1:nT
        if isempty(trs{isz,itf}) || isnan(RMSE.val(isz,itf)), continue; end
        tr = trs{isz,itf};
        n_samples_val = numel(tr.valInd);
        n = n_samples_val * Dout;

        % Store counts
        Kmat(isz,itf) = k;
        Nval(isz,itf) = n;

        % Info criteria from RMSE.val
        S = info_criteria_from_rmse(RMSE.val(isz,itf), n, k);
        AIC(isz,itf)  = S.AIC;
        AICc(isz,itf) = S.AICc;
        BIC(isz,itf)  = S.BIC;
    end
end

%% ----------------- Normalize (0 = best, 1 = worst) -----------------
AICc_norm = norm01(AICc);     % min is best
BIC_norm  = norm01(BIC);
Comb      = alpha*AICc_norm + (1-alpha)*BIC_norm;

%% ----------------- Identify best models -----------------
% By combined criterion:
[minComb, linIdxComb] = min(Comb,[],'all','omitnan');
[best_iS, best_iT] = ind2sub(size(Comb), linIdxComb);

% By validation RMSE:
[minRMSE, linIdxRMSE] = min(RMSE.val,[],'all','omitnan');
[bestRMSE_iS, bestRMSE_iT] = ind2sub(size(RMSE.val), linIdxRMSE);

%% ----------------- -----------------
[SZ, TF] = meshgrid(sizes, 1:nT);  

% Transpose so Z is [nT x nS]
Z_AICc = AICc_norm.';  Z_BIC = BIC_norm.';  Z_Comb = Comb.';  Z_RMSE = RMSE.val.';

figure('Color','w','Position',[60 60 1380 860]);

subplot(2,2,1);
surf(SZ, TF, Z_AICc, 'EdgeColor','none'); hold on; box on; grid minor; view(45,30);
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
zlabel('AICc (normalized)','FontSize',label_fntsz);
title('AICc (0 = best)','FontSize',title_fntsz);
yticks(1:nT); yticklabels(tfs); xlim([min(sizes) max(sizes)]);
cb = colorbar; cb.Label.String='AICc norm'; applyCosmetics(gca);

subplot(2,2,2);
surf(SZ, TF, Z_BIC, 'EdgeColor','none'); hold on; box on; grid minor; view(45,30);
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
zlabel('BIC (normalized)','FontSize',label_fntsz);
title('BIC (0 = best)','FontSize',title_fntsz);
yticks(1:nT); yticklabels(tfs); xlim([min(sizes) max(sizes)]);
cb = colorbar; cb.Label.String='BIC norm'; applyCosmetics(gca);

subplot(2,2,3);
surf(SZ, TF, Z_Comb, 'EdgeColor','none'); hold on; box on; grid minor; view(45,30);
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
zlabel(sprintf('Combined C_\\alpha (\\alpha=%.2f)', alpha),'FontSize',label_fntsz);
title('Combined information criterion (0 = best)','FontSize',title_fntsz);
yticks(1:nT); yticklabels(tfs); xlim([min(sizes) max(sizes)]);
cb = colorbar; cb.Label.String='C_\alpha'; applyCosmetics(gca);

% Mark best by combined criterion
if ~isnan(minComb)
    plot3(sizes(best_iS), best_iT, Comb(best_iS,best_iT), 'kp', 'MarkerFaceColor','y', 'MarkerSize',12);
    text(sizes(best_iS), best_iT, Comb(best_iS,best_iT), '  best C_\alpha', 'FontWeight','bold','FontSize',ticks_fntsz);
end

subplot(2,2,4);
surf(SZ, TF, Z_RMSE, 'EdgeColor','none'); hold on; box on; grid minor; view(45,30);
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
zlabel('RMSE (val)','FontSize',label_fntsz);
title('Validation RMSE (for reference)','FontSize',title_fntsz);
yticks(1:nT); yticklabels(tfs); xlim([min(sizes) max(sizes)]);
cb = colorbar; cb.Label.String='RMSE'; applyCosmetics(gca);

% Mark RMSE best
if ~isnan(minRMSE)
    plot3(sizes(bestRMSE_iS), bestRMSE_iT, RMSE.val(bestRMSE_iS,bestRMSE_iT), 'kp', 'MarkerFaceColor','c', 'MarkerSize',12);
    text(sizes(bestRMSE_iS), bestRMSE_iT, RMSE.val(bestRMSE_iS,bestRMSE_iT), '  best RMSE', 'FontWeight','bold','FontSize',ticks_fntsz);
end

if saveFigs
    if ~exist(outdir,'dir'); mkdir(outdir); end
    exportgraphics(gcf, fullfile(outdir, 'surf_AICc_BIC_Comb_RMSE.png'), 'Resolution', 200);
end

%% ----------------- Pareto (RMSE vs Params) -----------------
err  = RMSE.val(:);
pars = Kmat(:);
keep = ~isnan(err) & ~isnan(pars);
err  = err(keep);
pars = pars(keep);
isDom = false(size(err));
for i=1:numel(err)
    isDom(i) = any( (err<=err(i) & pars<pars(i)) | (err<err(i) & pars<=pars(i)) );
end
paretoMask = ~isDom;

figure('Color','w','Position',[120 120 700 520]); hold on; grid on; box on;
scatter(pars(~paretoMask), err(~paretoMask), 24, [0.6 0.6 0.6], 'filled', 'MarkerFaceAlpha', 0.5);
scatter(pars(paretoMask),  err(paretoMask),  36, 'filled', 'MarkerFaceAlpha', 0.9);
xlabel('Parameter count k'); ylabel('Validation RMSE'); title('Pareto: RMSE vs. model size');
applyCosmetics(gca);

if saveFigs
    exportgraphics(gcf, fullfile(outdir, 'pareto_rmse_vs_params.png'), 'Resolution', 200);
end

%% ----------------- Per-TF best summary -----------------
[best_rmse_per_tf, idx_size_per_tf] = min(RMSE.val, [], 1, 'omitnan');
best_size_per_tf = sizes(idx_size_per_tf);
best_AICc_per_tf = arrayfun(@(j) AICc(idx_size_per_tf(j), j), 1:nT);
best_BIC_per_tf  = arrayfun(@(j) BIC( idx_size_per_tf(j), j), 1:nT);
best_Comb_per_tf = arrayfun(@(j) Comb(idx_size_per_tf(j), j), 1:nT);

T = table( string(tfs(:)), best_size_per_tf(:), best_rmse_per_tf(:), ...
           best_AICc_per_tf(:), best_BIC_per_tf(:), best_Comb_per_tf(:), ...
           'VariableNames', {'transferFcn','bestSize_byRMSE','valRMSE','AICc','BIC','Comb'});
disp('== Per-TF best (by RMSE) with info criteria (raw) =='); disp(T);

%% ----------------- Assessment-----------------
fprintf('\n=== Assessment ===\n');
if ~isnan(minComb)
    fprintf('Best by combined criterion C_alpha (alpha=%.2f): size=%d, tf=%s\n', ...
        alpha, sizes(best_iS), tfs{best_iT});
    fprintf('  C_alpha=%.4f  (AICc_norm=%.4f, BIC_norm=%.4f)\n', ...
        Comb(best_iS,best_iT), AICc_norm(best_iS,best_iT), BIC_norm(best_iS,best_iT));
    fprintf('  RMSE.val=%.4g, R^2.val=%.3f, params k=%d, n_val=%d\n', ...
        RMSE.val(best_iS,best_iT), R2.val(best_iS,best_iT), Kmat(best_iS,best_iT), Nval(best_iS,best_iT));
end
if ~isnan(minRMSE)
    fprintf('Best by RMSE: size=%d, tf=%s  (RMSE.val=%.4g)\n', sizes(bestRMSE_iS), tfs{bestRMSE_iT}, minRMSE);
    fprintf('  AICc_norm=%.4f, BIC_norm=%.4f, params k=%d\n', ...
        AICc_norm(bestRMSE_iS,bestRMSE_iT), BIC_norm(bestRMSE_iS,bestRMSE_iT), Kmat(bestRMSE_iS,bestRMSE_iT));
end

%% ----------------- Heatmaps for 2D overview -----------------
figure('Color','w','Position',[80 80 1280 400]);

subplot(1,3,1);
imagesc(sizes, 1:nT, AICc_norm.'); axis xy; colorbar; clim([0 1]);
xlabel('Hidden units'); ylabel('Transfer function'); title('AICc (norm)');
yticks(1:nT); yticklabels(tfs); applyCosmetics(gca);

subplot(1,3,2);
imagesc(sizes, 1:nT, BIC_norm.'); axis xy; colorbar; clim([0 1]);
xlabel('Hidden units'); ylabel('Transfer function'); title('BIC (norm)');
yticks(1:nT); yticklabels(tfs); applyCosmetics(gca);

subplot(1,3,3);
imagesc(sizes, 1:nT, Comb.'); axis xy; colorbar; clim([0 1]);
xlabel('Hidden units'); ylabel('Transfer function'); title(sprintf('C_\\alpha (\\alpha=%.2f)',alpha));
yticks(1:nT); yticklabels(tfs); applyCosmetics(gca);

if saveFigs
    exportgraphics(gcf, fullfile(outdir, 'heatmaps_info_criteria.png'), 'Resolution', 200);
end

%% ----------------- Done -----------------
disp('Analysis finished.');

%% ----------------- Helpers -----------------

function k = count_params_1layer(Din,H,Dout)
    k = (Din*H + H) + (H*Dout + Dout);
end

function S = info_criteria_from_rmse(RMSE_val, n, k)
    mse = max(realmin, RMSE_val.^2);
    S.AIC  = n*log(mse) + 2*k;
    if (n - k - 1) > 0
        S.AICc = S.AIC + (2*k*(k+1)) / (n - k - 1);
    else
        S.AICc = inf; 
    end
    S.BIC  = n*log(mse) + k*log(max(1,n));
end

function S = info_criteria_from_rmse_general(RMSE_val, n, k, constL)
    % General definition using log-likelihood
    % Eq (4): AIC = 2k - 2lnL
    % Eq (5): BIC = k*ln(n) - 2lnL
    % AICc: small-sample corrected AIC
    
    if nargin < 4, constL = 0; end 
    
    % Approximate log-likelihood for Gaussian errors
    lnL = constL - 0.5 * n * log(RMSE_val^2);

    % Information criteria
    S.AIC  = 2*k - 2*lnL;
    S.BIC  = k*log(n) - 2*lnL;

    % AICc correction
    if (n - k - 1) > 0
        S.AICc = S.AIC + (2*k*(k+1)) / (n - k - 1);
    else
        S.AICc = inf; 
    end
end

