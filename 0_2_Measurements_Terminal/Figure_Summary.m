%% One-figure summary of the 3-step NN pipeline
% Author: Hobbani
% Date: 01.04.2026

clear; clc; close all;

%% ---------- Files ----------
file_sweep   = 'terminal_nmpc_nn_1layer_tf_sweep.mat';  
file_optims  = 'terminal_nmpc_nn_1layer_optims.mat'; 
file_dataset = 'terminal_nmpc_training_norm.mat';  

%% ---------- Load sweep (sizes, tfs, RMSE/R2, models/trs) ----------
S = load(file_sweep);
sizes   = S.sizes;
tfs     = S.tfs;
RMSE    = S.RMSE;   
R2      = S.R2;     
models  = S.models;  
trs     = S.trs;

[Din, Dout] = infer_inout_from_models(models, S);

%% ---------- Compute info criteria from validation RMSE ----------
% Parameter count for 1-hidden-layer MLP: k = (Din*H + H) + (H*Dout + Dout)
[nS, nT] = size(RMSE.val);
Kmat     = nan(nS,nT);  
Nval     = nan(nS,nT); 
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
results = O.results;  
names   = string(results.optims(:));

% Prepare mean+-std RMSE
RMSEm = results.means.RMSE; 
RMSEs = results.std.RMSE;  
nO    = numel(names);
X     = 1:nO;

bestModel = struct('net',[],'tr',[],'optim','');
if isfield(O,'bestModel') && isfield(O.bestModel,'optim') && strcmpi(O.bestModel.optim,'trainbr')
    bestModel = O.bestModel;
elseif isfield(O,'trainlmModel') && ~isempty(O.trainlmModel)
    bestModel = O.trainlmModel;
else
    warning('No saved trainbr model found. Retraining a trainlm model for parity plots...');
    arch.hiddenSize = results.arch.hiddenSize;
    arch.hiddenTF   = results.arch.hiddenTF;
    bestModel = retrain_trainlm_for_parity(file_dataset, arch);
end

D = load(file_dataset, "Xn", "Y", "input_keys", "target_keys");
Xtrn = D.Xn.';   % [Din x N]
Ytrg = D.Y.';    % [Dout x N]

%% ---------- one figure with 2x3 subplots ----------
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;

figure('Color','w','Position',[60 60 2500 1300]);

% AICc heatmap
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

% BIC heatmap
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

% Combined criterion 
subplot(2,3,3);
imagesc(sizes, 1:nT, Comb.'); axis xy; hold on; cb = colorbar;
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
title(sprintf('C_\\alpha (\\alpha=%.2f), 0 = best', alpha),'FontSize',title_fntsz);
set(gca,'YTick',1:nT,'YTickLabel',tfs,'FontSize',ticks_fntsz);

if ~isnan(minComb)
    plot(sizes(best_iS), best_iT, 'kp', ...
         'MarkerFaceColor','y', 'MarkerSize',12, 'LineWidth',1.2);
    rmse_val = RMSE.val(best_iS, best_iT);
    r2_val   = R2.val(best_iS, best_iT);
    txt = sprintf('min C_\\alpha\nRMSE_{policy}(val)=%.4g\nR^2_{policy}(val)=%.3f', rmse_val, r2_val);
    text(sizes(best_iS), best_iT-0.4, txt, ...
        'Color','k', 'FontSize',ticks_fntsz, ...
        'FontWeight','bold', ...
        'HorizontalAlignment','center', ...
        'VerticalAlignment','top', ...
        'BackgroundColor','w', 'Margin',4);
end

% RMSE (mean +- std) for selected optimizer only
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
ylabel('RMSE_{terminal policy} [m/s]','FontSize',label_fntsz);
title(sprintf('RMSE_{terminal policy} for %s (mean \\pm std)', selName), ...
      'FontSize', title_fntsz);
legend([b1 b2 b3], ...
    {sprintf('Train_{%s}: %.4f \\pm %.4f', bestModel.optim, RMSEm.train(selIdx), RMSEs.train(selIdx)), ...
     sprintf('Val_{%s}: %.4f \\pm %.4f',   bestModel.optim, RMSEm.val(selIdx),   RMSEs.val(selIdx)), ...
     sprintf('Test_{%s}: %.4f \\pm %.4f',  bestModel.optim, RMSEm.test(selIdx),  RMSEs.test(selIdx))}, ...
    'Location', 'northwest', 'FontSize', legend_fntsz);

% Parity plot — Output 1 (Left Chain Set Velocity)
subplot(2,3,5); hold on; grid minor; axis equal;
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
    {sprintf('Train: R^2_{terminal policy}=%.4f, RMSE_{terminal policy}=%.4f', r2Splits.train, rmseSplits.train), ...
     sprintf('Val: R^2_{terminal policy}=%.4f, RMSE_{terminal policy}=%.4f',   r2Splits.val,   rmseSplits.val), ...
     sprintf('Test: R^2_{terminal policy}=%.4f, RMSE_{terminal policy}=%.4f',  r2Splits.test,  rmseSplits.test)}, ...
    'Location','best','FontSize',legend_fntsz);
set(gca,'FontSize',ticks_fntsz);

% Parity plot — Output 2 (Right Chain Set Velocity)
subplot(2,3,6); hold on; grid minor; axis equal;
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
    {sprintf('Train: R^2_{terminal policy}=%.4f, RMSE_{terminal policy}=%.4f', r2Splits2.train, rmseSplits2.train), ...
     sprintf('Val: R^2_{terminal policy}=%.4f, RMSE_{terminal policy}=%.4f',   r2Splits2.val,   rmseSplits2.val), ...
     sprintf('Test: R^2_{terminal policy}=%.4f, RMSE_{terminal policy}=%.4f',  r2Splits2.test,  rmseSplits2.test)}, ...
    'Location','best','FontSize',legend_fntsz);
set(gca,'FontSize',ticks_fntsz);
savefig(gcf,"nn_training_selection_retraining.fig")
exportgraphics(gcf, 'nn_training_selection_retraining.png', 'Resolution', 600);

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
    [net, tr] = train(net, Xtrn, Ytrg, 'useGPU','no');
    M.net = net; M.tr = tr; M.optim = 'trainlm';
end

function [sets, rmseOut, r2Out] = parity_for_output(model, X, Y, outIdx)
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
