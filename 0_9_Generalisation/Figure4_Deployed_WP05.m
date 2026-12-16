%% WP05: Fig. 5 with the parity plots of the deployed network
% Author: Hobbani
% Copy of 0_1_Measurements_Nested/Figure_Summary.m. Only differences: the data files are
% read from ../0_1_Measurements_Nested, the parity plots (bottom row) use the network that
% runs on the robot, bestModels(1,2) of the optimizer study (trainlm, seed 1027;
% identical to nn1layer_best_trainlm.m, see WP06_Residuals_InfoCriteria.m),
% instead of results.best, and the figure is written to WP05_out/Figure_5_deployed.png.
%
% Original header:
%% One-figure summary of the 3-step NN pipeline
% Subplots (2x3):
% (2,3,1) AICc heatmap
% (2,3,2) BIC heatmap
% (2,3,3) Combined IC heatmap with star + RMSE/R^2 text at the minimum
% (2,3,4) RMSE (mean ± std) bars for all optimizers (train/val/test)
% (2,3,5) Parity plot Output 1 (Left Chain Set Velocity) — trainlm (m/s)
% (2,3,6) Parity plot Output 2 (Right Chain Set Velocity) — trainlm (m/s)

clear; clc; close all;

%% ---------- Files ----------
file_sweep   = fullfile('..','0_1_Measurements_Nested','nested_nmpc_nn_1layer_tf_sweep.mat');   % Step 1 saved
file_optims  = fullfile('..','0_1_Measurements_Nested','nested_nmpc_nn_1layer_optims.mat');     % Step 3 saved
file_dataset = fullfile('..','0_1_Measurements_Nested','nested_nmpc_training_norm.mat');        % fallback for parity retrain

%% ---------- Load sweep (sizes, tfs, RMSE/R2, models/trs, etc.) ----------
S = load(file_sweep);
sizes   = S.sizes;
tfs     = S.tfs;
RMSE    = S.RMSE;    % struct with .train/.val/.test [nS x nT]
R2      = S.R2;      % struct with .train/.val/.test [nS x nT]
models  = S.models;  % cell grids (may be partially empty)
trs     = S.trs;

% Discover Din/Dout from any available net
[Din, Dout] = infer_inout_from_models(models, S);

%% ---------- Compute info criteria from validation RMSE ----------
% Parameter count for 1-hidden-layer MLP:
% k = (Din*H + H) + (H*Dout + Dout)
[nS, nT] = size(RMSE.val);
Kmat     = nan(nS,nT);  % params per (H,TF)
Nval     = nan(nS,nT);  % scalar residuals = (#val samples)*Dout
AICc     = nan(nS,nT);
BIC      = nan(nS,nT);

for iS = 1:nS
    H = sizes(iS);
    k = (Din*H + H) + (H*Dout + Dout);
    for iT = 1:nT
        if isnan(RMSE.val(iS,iT)) || isempty(trs{iS,iT}), continue; end
        tr = trs{iS,iT};
        n  = numel(tr.valInd) * Dout;
        [aicc, bic] = aicc_bic_from_rmse(RMSE.val(iS,iT), n, k);
        AICc(iS,iT) = aicc;
        BIC(iS,iT)  = bic;
        Kmat(iS,iT) = k;
        Nval(iS,iT) = n;
    end
end

% Normalize to [0,1] (0 = best)
AICc_n = norm01(AICc);
BIC_n  = norm01(BIC);
alpha  = 0.5;
Comb   = alpha*AICc_n + (1-alpha)*BIC_n;

% Find minimum of Combined
[minComb, linIdx] = min(Comb, [], 'all', 'omitnan');
[best_iS, best_iT] = ind2sub(size(Comb), linIdx);

%% ---------- Load optimizer results ----------
O = load(file_optims);
results = O.results;  % has means/std, names, arch info
names   = string(results.optims(:));

% Prepare mean±std RMSE
RMSEm = results.means.RMSE;   % struct with .train/.val/.test  [nO x 1]
RMSEs = results.std.RMSE;     % same fields
nO    = numel(names);
X     = 1:nO;

% We need a trainlm model for parity plots:
% 1) If bestModel is trainlm, use it.
% 2) Otherwise, try to find pre-saved variable 'trainlmModel' in the optims file.
% 3) Otherwise, retrain a single trainlm net using the selected architecture.
bestModel = struct('net',[],'tr',[],'optim','');
if true
    bestModel = O.bestModels(1,2);
    assert(strcmpi(bestModel.optim,'trainlm') && bestModel.seed == 1027, 'unexpected deployed model');
    fprintf('Parity plots: %s, seed %d (deployed network)\n', bestModel.optim, bestModel.seed);
elseif isfield(O,'bestModel') && isfield(O.bestModel,'optim') && strcmpi(O.bestModel.optim,'trainlm')
    bestModel = O.bestModel;
elseif isfield(O,'trainlmModel') && ~isempty(O.trainlmModel)
    bestModel = O.trainlmModel;
else
    % Fallback: retrain a quick trainlm model using the selected architecture
    warning('No saved trainlm model found. Retraining a trainlm model for parity plots...');
    arch.hiddenSize = results.arch.hiddenSize;
    arch.hiddenTF   = results.arch.hiddenTF;
    bestModel = retrain_trainlm_for_parity(file_dataset, arch);
end

% Load dataset for parity plotting
D = load(file_dataset, "Xn", "Y", "input_keys", "target_keys");
Xtrn = D.Xn.';   % [Din x N]
Ytrg = D.Y.';    % [Dout x N]

%% ---------- Plot: one figure with 2x3 subplots ----------
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;

figure('Color','w','Position',[60 60 2500 1300]);

% (2,3,1) AICc heatmap + star at minimum
subplot(2,3,1);
imagesc(sizes, 1:nT, AICc_n.'); axis xy; colorbar; hold on;
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
title('AICc (normalized, 0 = best)','FontSize',title_fntsz);
set(gca,'YTick',1:nT,'YTickLabel',tfs,'FontSize',ticks_fntsz);

[minAICc, linIdxAICc] = min(AICc_n, [], 'all', 'omitnan');
[bestAICc_iS, bestAICc_iT] = ind2sub(size(AICc_n), linIdxAICc);
if ~isnan(minAICc)
    plot(sizes(bestAICc_iS), bestAICc_iT, 'kp', ...
         'MarkerFaceColor','y', 'MarkerSize',12, 'LineWidth',1.2);
end

% (2,3,2) BIC heatmap + star at minimum
subplot(2,3,2);
imagesc(sizes, 1:nT, BIC_n.'); axis xy; colorbar; hold on;
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
title('BIC (normalized, 0 = best)','FontSize',title_fntsz);
set(gca,'YTick',1:nT,'YTickLabel',tfs,'FontSize',ticks_fntsz);

[minBIC, linIdxBIC] = min(BIC_n, [], 'all', 'omitnan');
[bestBIC_iS, bestBIC_iT] = ind2sub(size(BIC_n), linIdxBIC);
if ~isnan(minBIC)
    plot(sizes(bestBIC_iS), bestBIC_iT, 'kp', ...
         'MarkerFaceColor','y', 'MarkerSize',12, 'LineWidth',1.2);
end

% (2,3,3) Combined criterion heatmap + star + RMSE/R^2 text
subplot(2,3,3);
imagesc(sizes, 1:nT, Comb.'); axis xy; hold on; cb = colorbar;
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
title(sprintf('C_\\alpha (\\alpha=%.2f), 0 = best', alpha),'FontSize',title_fntsz);
set(gca,'YTick',1:nT,'YTickLabel',tfs,'FontSize',ticks_fntsz);

if ~isnan(minComb)
    plot(sizes(best_iS), best_iT, 'kp', ...
         'MarkerFaceColor','y', 'MarkerSize',12, 'LineWidth',1.2);

    % Compose annotation with line breaks
    rmse_val = RMSE.val(best_iS, best_iT);
    r2_val   = R2.val(best_iS, best_iT);
    txt = sprintf('min C_\\alpha\nRMSE_{policy}(val)=%.4g\nR^2_{policy}(val)=%.3f', rmse_val, r2_val);

    % Place the text below the marker
    text(sizes(best_iS), best_iT-0.4, txt, ...
        'Color','k', 'FontSize',ticks_fntsz, ...
        'FontWeight','bold', ...
        'HorizontalAlignment','center', ...
        'VerticalAlignment','top', ...
        'BackgroundColor','w', 'Margin',4);
end

% (2,3,4) RMSE (mean ± std) for selected optimizer only
subplot(2,3,4); hold on; grid minor;
selIdx = results.best.idx;
selName = char(names(selIdx));
xSel = 1:3;
ySel = [RMSEm.train(selIdx), RMSEm.val(selIdx), RMSEm.test(selIdx)];
eSel = [RMSEs.train(selIdx), RMSEs.val(selIdx), RMSEs.test(selIdx)];
b1 = bar(xSel(1), ySel(1), 0.6, 'FaceAlpha', 0.85);
b2 = bar(xSel(2), ySel(2), 0.6, 'FaceAlpha', 0.85);
b3 = bar(xSel(3), ySel(3), 0.6, 'FaceAlpha', 0.85);
errorbar(xSel, ySel, eSel, 'k.', 'LineWidth', 1.2);
set(gca, 'XTick', xSel, ...
         'XTickLabel', {'Train','Val','Test'}, ...
         'FontSize', ticks_fntsz);
ylabel('RMSE_{nested policy} [m/s]','FontSize',label_fntsz);
title(sprintf('RMSE_{nested policy} for %s (mean \\pm std)', selName), ...
      'FontSize', title_fntsz);
legend([b1 b2 b3], ...
    {sprintf('Train_{%s}: %.4f \\pm %.4f', bestModel.optim, RMSEm.train(selIdx), RMSEs.train(selIdx)), ...
     sprintf('Val_{%s}: %.4f \\pm %.4f',   bestModel.optim, RMSEm.val(selIdx),   RMSEs.val(selIdx)), ...
     sprintf('Test_{%s}: %.4f \\pm %.4f',  bestModel.optim, RMSEm.test(selIdx),  RMSEs.test(selIdx))}, ...
    'Location', 'southwest', 'FontSize', legend_fntsz);

% (2,3,5) Parity plot — Output 1 (Left Chain Set Velocity), trainlm
subplot(2,3,5); hold on; grid minor;
[trSets, rmseSplits, r2Splits] = parity_for_output(bestModel, Xtrn, Ytrg, 1);
s1 = scatter(trSets.train.true, trSets.train.pred, 12, 'filled', 'MarkerFaceAlpha',0.6);
s2 = scatter(trSets.val.true,   trSets.val.pred,   12, 'filled', 'MarkerFaceAlpha',0.6);
s3 = scatter(trSets.test.true,  trSets.test.pred,  12, 'filled', 'MarkerFaceAlpha',0.85);
mn = min([trSets.train.true, trSets.train.pred, trSets.val.true, ...
          trSets.val.pred, trSets.test.true, trSets.test.pred], [], 'all');
mx = max([trSets.train.true, trSets.train.pred, trSets.val.true, ...
          trSets.val.pred, trSets.test.true, trSets.test.pred], [], 'all');
plot([mn mx],[mn mx],'k--','LineWidth',1.1);
xlabel('Measured [m/s]','FontSize',label_fntsz);
ylabel('Model [m/s]','FontSize',label_fntsz);
title('Left Chain Set Velocity — trainlm','FontSize',title_fntsz);
legend([s1 s2 s3], ...
    {sprintf('Train: R^2_{nested policy}=%.4f, RMSE_{nested policy}=%.4f', r2Splits.train, rmseSplits.train), ...
     sprintf('Val: R^2_{nested policy}=%.4f, RMSE_{nested policy}=%.4f',   r2Splits.val,   rmseSplits.val), ...
     sprintf('Test: R^2_{nested policy}=%.4f, RMSE_{nested policy}=%.4f',  r2Splits.test,  rmseSplits.test)}, ...
    'Location','northwest','FontSize',legend_fntsz);
set(gca,'FontSize',ticks_fntsz); xlim([-0.6 0.6]); ylim([-0.6 1.05]);

% (2,3,6) Parity plot — Output 2 (Right Chain Set Velocity), trainlm
subplot(2,3,6); hold on; grid minor;
[trSets2, rmseSplits2, r2Splits2] = parity_for_output(bestModel, Xtrn, Ytrg, 2);
s1 = scatter(trSets2.train.true, trSets2.train.pred, 12, 'filled', 'MarkerFaceAlpha',0.6);
s2 = scatter(trSets2.val.true,   trSets2.val.pred,   12, 'filled', 'MarkerFaceAlpha',0.6);
s3 = scatter(trSets2.test.true,  trSets2.test.pred,  12, 'filled', 'MarkerFaceAlpha',0.85);
mn = min([trSets2.train.true, trSets2.train.pred, trSets2.val.true, ...
          trSets2.val.pred, trSets2.test.true, trSets2.test.pred], [], 'all');
mx = max([trSets2.train.true, trSets2.train.pred, trSets2.val.true, ...
          trSets2.val.pred, trSets2.test.true, trSets2.test.pred], [], 'all');
plot([mn mx],[mn mx],'k--','LineWidth',1.1);
xlabel('Measured [m/s]','FontSize',label_fntsz);
ylabel('Model [m/s]','FontSize',label_fntsz);
title('Right Chain Set Velocity — trainlm','FontSize',title_fntsz);
legend([s1 s2 s3], ...
    {sprintf('Train: R^2_{nested policy}=%.4f, RMSE_{nested policy}=%.4f', r2Splits2.train, rmseSplits2.train), ...
     sprintf('Val: R^2_{nested policy}=%.4f, RMSE_{nested policy}=%.4f',   r2Splits2.val,   rmseSplits2.val), ...
     sprintf('Test: R^2_{nested policy}=%.4f, RMSE_{nested policy}=%.4f',  r2Splits2.test,  rmseSplits2.test)}, ...
    'Location','northwest','FontSize',legend_fntsz);
set(gca,'FontSize',ticks_fntsz); xlim([-0.6 0.6]); ylim([-0.6 1.05]);

if ~exist('WP05_out','dir'), mkdir('WP05_out'); end
exportgraphics(gcf, fullfile('WP05_out','Figure_5_deployed.png'), 'Resolution', 600);
fprintf('Parity (deployed) left  RMSE train/val/test: %.4f %.4f %.4f, R2 %.4f %.4f %.4f\n', rmseSplits.train, rmseSplits.val, rmseSplits.test, r2Splits.train, r2Splits.val, r2Splits.test);
fprintf('Parity (deployed) right RMSE train/val/test: %.4f %.4f %.4f, R2 %.4f %.4f %.4f\n', rmseSplits2.train, rmseSplits2.val, rmseSplits2.test, r2Splits2.train, r2Splits2.val, r2Splits2.test);

%% ================= Helpers =================
function [Din, Dout] = infer_inout_from_models(models, S)
    ii = find(~cellfun(@isempty,models),1);
    if ~isempty(ii)
        [iS,iT] = ind2sub(size(models), ii);
        net0 = models{iS,iT};
        Din  = size(net0.IW{1},2);
        Dout = size(net0.LW{2,1},1);
    else
        % Fallback via best.net if available
        if isfield(S,'best') && isfield(S.best,'net') && ~isempty(S.best.net)
            Din  = size(S.best.net.IW{1},2);
            Dout = size(S.best.net.LW{2,1},1);
        else
            error('Could not infer Din/Dout from models. Please provide at least one trained net in the sweep file.');
        end
    end
end

function [aicc, bic] = aicc_bic_from_rmse(rmse, n, k)
    % Gaussian residual assumption; use rmse^2 as MSE surrogate
    mse  = max(realmin, rmse.^2);
    aic  = n*log(mse) + 2*k;
    if (n - k - 1) > 0
        aicc = aic + (2*k*(k+1))/(n - k - 1);
    else
        aicc = inf;
    end
    bic = n*log(mse) + k*log(max(1,n));
end

function Z = norm01(X)
    xmin = nanmin(X,[],'all'); xmax = nanmax(X,[],'all');
    Z = (X - xmin) ./ max(eps, (xmax - xmin));
end

function M = retrain_trainlm_for_parity(file_dataset, arch)
    D = load(file_dataset, "Xn", "Y");
    Xtrn = D.Xn.'; Ytrg = D.Y.';
    rng(1234);
    net = fitnet(arch.hiddenSize, 'trainlm');
    net.layers{1}.transferFcn = arch.hiddenTF;
    net.divideMode = 'sample';
    net.divideParam.trainRatio = 0.70;
    net.divideParam.valRatio   = 0.15;
    net.divideParam.testRatio  = 0.15;
    net.performFcn          = 'mse';
    net.trainParam.epochs   = 2000;
    net.trainParam.max_fail = 12;
    net.trainParam.min_grad = 1e-9;
    [net, tr] = train(net, Xtrn, Ytrg, 'useGPU','no'); % trainlm usually CPU
    M.net = net; M.tr = tr; M.optim = 'trainlm';
end

function [sets, rmseOut, r2Out] = parity_for_output(model, X, Y, outIdx)
    % Returns true/pred splits and RMSE/R^2 per split for the requested output index
    if isempty(model) || isempty(model.net) || isempty(model.tr)
        error('No model available for parity plotting.');
    end

    net = model.net;
    tr  = model.tr;
    Yhat = net(X);

    N = size(Y,2);
    trn = tr.trainInd(:).'; trn = trn(trn>=1 & trn<=N);
    val = tr.valInd(:).';   val = val(val>=1 & val<=N);
    tst = tr.testInd(:).';  tst = tst(tst>=1 & tst<=N);

    sets.train.true = Y(outIdx, trn);  sets.train.pred = Yhat(outIdx, trn);
    sets.val.true   = Y(outIdx, val);  sets.val.pred   = Yhat(outIdx, val);
    sets.test.true  = Y(outIdx, tst);  sets.test.pred  = Yhat(outIdx, tst);

    rmseFun = @(a,b) sqrt(mean((a-b).^2));
    r2Fun   = @(a,b) 1 - sum((a-b).^2) / max(eps, sum((a-mean(a)).^2));

    rmseOut.train = rmseFun(sets.train.true, sets.train.pred);
    rmseOut.val   = rmseFun(sets.val.true,   sets.val.pred);
    rmseOut.test  = rmseFun(sets.test.true,  sets.test.pred);

    r2Out.train = r2Fun(sets.train.true, sets.train.pred);
    r2Out.val   = r2Fun(sets.val.true,   sets.val.pred);
    r2Out.test  = r2Fun(sets.test.true,  sets.test.pred);
end
