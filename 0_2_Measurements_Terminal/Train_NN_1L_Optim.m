%% 1-LAYER NN: Optimizer sweep for fixed architecture (size=60, tf=tansig)
% Author: Hobbani
% Date: 01.04.2026
clear; clc; close all;

%% ---------- Plot cosmetics ----------
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
applyCosmetics = @(ax) set(ax, 'FontSize', ticks_fntsz);

%% ---------- Load normalized data ----------
load("terminal_nmpc_training_norm.mat", "Xn", "Y", "scaler", "input_keys", "target_keys");
Xtrn = Xn.';        
Ytrg = Y.';              

Din  = size(Xtrn,1);
Dout = size(Ytrg,1);

%% ---------- Fixed architecture from previous sweep ----------
hiddenSize = 60;
hiddenTF   = 'tansig'; 

%% ---------- Optimizers to test ----------
optims = { ...
 'trainlm',  ... % Levenberg-Marquardt
 'trainbr',  ... % Bayesian Regularization
 'trainbfg', ... % BFGS Quasi-Newton
 'trainrp',  ... % Resilient Backprop
 'trainscg', ... % Scaled Conjugate Gradient
 'traincgb', ... % Conj. Grad. with Powell/Beale Restarts
 'traincgf', ... % Fletcher-Powell Conj. Grad.
 'traincgp', ... % Polak-Ribiére Conj. Grad.
 'trainoss', ... % One Step Secant
 'traingdx', ... % Variable LR Gradient Descent
 'traingdm', ... % Gradient Descent with Momentum
 'traingd'       % Plain Gradient Descent
};

fprintf('Testing %d optimizers...\n', numel(optims));

%% ---------- Train/val/test split + training params ----------
rng(42);
div.train = 0.70; div.val = 0.15; div.test = 0.15;

maxEpochs     = 2000;
earlyStopFail = 12;       % 'max_fail' for validation checks
minGrad       = 1e-9;

% For robustness, repeat per optimizer with different seeds
numRepeats = 10;        

%% ---------- Helpers ----------
avgRMSE = @(E) sqrt(mean(E.^2, 'all'));         
r2score = @(Ytrue,Yhat) 1 - sum((Ytrue-Yhat).^2, 'all') ./ ...
                        max(eps, sum((Ytrue-mean(Ytrue,2)).^2,'all'));

count_params = @(Din,H,Dout) (Din*H + H) + (H*Dout + Dout);

paramCount = count_params(Din, hiddenSize, Dout);

%% ---------- Preallocate ----------
nO = numel(optims);
RMSE.train = nan(nO, numRepeats);
RMSE.val   = nan(nO, numRepeats);
RMSE.test  = nan(nO, numRepeats);
R2.train   = nan(nO, numRepeats);
R2.val     = nan(nO, numRepeats);
R2.test    = nan(nO, numRepeats);
trainTime  = nan(nO, numRepeats);

bestModels(nO, numRepeats) = struct('net',[], 'tr',[], 'seed',[], 'optim','');

%% ---------- Sweep over optimizers ----------
for io = 1:nO
    trainFcn = optims{io};
    fprintf('\n== Optimizer: %s ==\n', trainFcn);

    for rep = 1:numRepeats
        seed = 1000 + 13*rep + io; rng(seed);

        % Build network
        net = fitnet(hiddenSize, trainFcn);
        net.performFcn          = 'mse';
        net.trainParam.epochs   = maxEpochs;
        net.trainParam.max_fail = earlyStopFail;
        net.trainParam.min_grad = minGrad;

        % Transfer functions
        net.layers{1}.transferFcn = hiddenTF;  

        % Data division
        net.divideMode = 'sample';
        net.divideParam.trainRatio = div.train;
        net.divideParam.valRatio   = div.val;
        net.divideParam.testRatio  = div.test;

        % Some solvers dislike GPU; keep 'useGPU' best-effort
        tryGPU = {'trainlm','trainbr'}; 
        useGPU = 'yes';
        if ismember(trainFcn, tryGPU)
            useGPU = 'no';
        end

        % Train
        try
            tic;
            [net, tr] = train(net, Xtrn, Ytrg, 'useGPU', useGPU);
            trainTime(io,rep) = toc;
        catch ME
            warning('Training failed for %s (rep %d): %s', trainFcn, rep, ME.message);
            continue;
        end

        % Evaluate
        Yhat = net(Xtrn);
        trInd = tr.trainInd; vaInd = tr.valInd; teInd = tr.testInd;

        RMSE.train(io,rep) = avgRMSE(Ytrg(:,trInd) - Yhat(:,trInd));
        RMSE.val(io,rep)   = avgRMSE(Ytrg(:,vaInd) - Yhat(:,vaInd));
        RMSE.test(io,rep)  = avgRMSE(Ytrg(:,teInd) - Yhat(:,teInd));

        R2.train(io,rep) = r2score(Ytrg(:,trInd), Yhat(:,trInd));
        R2.val(io,rep)   = r2score(Ytrg(:,vaInd), Yhat(:,vaInd));
        R2.test(io,rep)  = r2score(Ytrg(:,teInd), Yhat(:,teInd));

        bestModels(io,rep).net   = net;
        bestModels(io,rep).tr    = tr;
        bestModels(io,rep).seed  = seed;
        bestModels(io,rep).optim = trainFcn;

        fprintf('  rep=%d: val RMSE=%.4g, val R^2=%.3f, time=%.2fs\n', ...
            rep, RMSE.val(io,rep), R2.val(io,rep), trainTime(io,rep));
    end
end

%% ---------- Aggregate results across repeats ----------
RMSEm.train = mean(RMSE.train,2,'omitnan');  RMSEs.train = std(RMSE.train,0,2,'omitnan');
RMSEm.val   = mean(RMSE.val,2,'omitnan');    RMSEs.val   = std(RMSE.val,0,2,'omitnan');
RMSEm.test  = mean(RMSE.test,2,'omitnan');   RMSEs.test  = std(RMSE.test,0,2,'omitnan');

R2m.train = mean(R2.train,2,'omitnan');  R2s.train = std(R2.train,0,2,'omitnan');
R2m.val   = mean(R2.val,2,'omitnan');    R2s.val   = std(R2.val,0,2,'omitnan');
R2m.test  = mean(R2.test,2,'omitnan');   R2s.test  = std(R2.test,0,2,'omitnan');

Tmean = mean(trainTime,2,'omitnan');

%% ---------- Pick best optimizer  ----------
[~, orderRMSE] = sort(RMSEm.val, 'ascend', 'MissingPlacement','last');
bestIdx = orderRMSE(1);
% tie-breaker if next equals within 1%:
if numel(orderRMSE)>=2
    j = orderRMSE(2);
    if ~isnan(RMSEm.val(j)) && RMSEm.val(j) <= 1.01*RMSEm.val(bestIdx)
        if Tmean(j) < Tmean(bestIdx)
            bestIdx = j;
        end
    end
end

bestOptim = optims{bestIdx};
[~, repBest] = min(RMSE.val(bestIdx,:), [], 'omitnan');
bestModel = bestModels(bestIdx, repBest);

fprintf('\n== Best optimizer: %s ==\n', bestOptim);
fprintf('  mean val RMSE = %.4g (± %.4g), mean time = %.2fs\n', ...
    RMSEm.val(bestIdx), RMSEs.val(bestIdx), Tmean(bestIdx));

%% ---------- Save results ----------
results.arch.hiddenSize = hiddenSize;
results.arch.hiddenTF   = hiddenTF;
results.optims          = optims;
results.RMSE            = RMSE;  results.R2 = R2;  results.trainTime = trainTime;
results.means.RMSE      = RMSEm; results.means.R2 = R2m; results.meanTime = Tmean;
results.std.RMSE        = RMSEs; results.std.R2   = R2s;
results.best.idx        = bestIdx; results.best.optim = bestOptim; results.best.rep = repBest;
results.paramCount      = paramCount;

save('terminal_nmpc_nn_1layer_optims.mat');

%% ---------- PLOTS ----------
names = string(optims);

% RMSE (train/val/test)
figure('Color', 'w', 'Position', [50 50 1000 800]);
hold on; grid minor;
X = 1:numel(names);
b1 = bar(X-0.2, RMSEm.train, 0.25, 'FaceAlpha',0.8); 
b2 = bar(X,      RMSEm.val,   0.25, 'FaceAlpha',0.8); 
b3 = bar(X+0.2,  RMSEm.test,  0.25, 'FaceAlpha',0.8);
errorbar(X-0.2, RMSEm.train, RMSEs.train, 'k.', 'LineWidth',1);
errorbar(X,     RMSEm.val,   RMSEs.val,   'k.', 'LineWidth',1);
errorbar(X+0.2, RMSEm.test,  RMSEs.test,  'k.', 'LineWidth',1);
set(gca,'XTick',X,'XTickLabel',names); xtickangle(45);
ylabel('RMSE'); title('RMSE (mean ± std)'); legend({'Train','Val','Test'},'Location','best');
applyCosmetics(gca);

% Bar plot for selected optimizer only
figure('Color', 'w', 'Position', [50 50 2500 1200]);
subplot(2,3,1); hold on; grid minor;
idxPlot = bestIdx;  
xBar = 1:3;
yBar = [RMSEm.train(idxPlot), RMSEm.val(idxPlot), RMSEm.test(idxPlot)];
eBar = [RMSEs.train(idxPlot), RMSEs.val(idxPlot), RMSEs.test(idxPlot)];
C = lines(3);
b1 = bar(xBar(1), yBar(1), 0.55, 'FaceColor', C(1,:), 'EdgeColor', 'k');
b2 = bar(xBar(2), yBar(2), 0.55, 'FaceColor', C(2,:), 'EdgeColor', 'k');
b3 = bar(xBar(3), yBar(3), 0.55, 'FaceColor', C(3,:), 'EdgeColor', 'k');
errorbar(xBar, yBar, eBar, 'k.', 'LineWidth', 1.2, 'CapSize', 10);
set(gca, 'XTick', xBar, 'XTickLabel', {'Train','Val','Test'});
ylabel('RMSE_{terminal policy} [m/s]');
title(sprintf('RMSE_{terminal policy} for %s (mean \\pm std)', bestOptim), 'FontSize', title_fntsz);
leg1 = sprintf('Train: %.4f \\pm %.4f', RMSEm.train(idxPlot), RMSEs.train(idxPlot));
leg2 = sprintf('Val: %.4f \\pm %.4f',   RMSEm.val(idxPlot),   RMSEs.val(idxPlot));
leg3 = sprintf('Test: %.4f \\pm %.4f',  RMSEm.test(idxPlot),  RMSEs.test(idxPlot));
legend([b1 b2 b3], {leg1, leg2, leg3}, ...
       'Location', 'best', 'Box', 'on', 'FontSize', legend_fntsz-1);
applyCosmetics(gca);

% Parity plots for best model (per output) with R^2 and RMSE
if ~isempty(bestModel.net) && ~isempty(bestModel.tr)
    N = size(Ytrg,2);
    trn = bestModel.tr.trainInd(:).'; trn = trn(trn>=1 & trn<=N);
    val = bestModel.tr.valInd(:).';   val = val(val>=1 & val<=N);
    tst = bestModel.tr.testInd(:).';  tst = tst(tst>=1 & tst<=N);
    Yhat_all = bestModel.net(Xtrn);
    C = lines(3);
    for o = 1:size(Ytrg,1)
        subplot(2,3,o+1); hold on; grid minor; axis equal;
        y_trn = Ytrg(o,trn);  yh_trn = Yhat_all(o,trn);
        y_val = Ytrg(o,val);  yh_val = Yhat_all(o,val);
        y_tst = Ytrg(o,tst);  yh_tst = Yhat_all(o,tst);
        rmse_trn = sqrt(mean((y_trn - yh_trn).^2));
        rmse_val = sqrt(mean((y_val - yh_val).^2));
        rmse_tst = sqrt(mean((y_tst - yh_tst).^2));
        r2_trn = 1 - sum((y_trn - yh_trn).^2) / max(eps, sum((y_trn - mean(y_trn)).^2));
        r2_val = 1 - sum((y_val - yh_val).^2) / max(eps, sum((y_val - mean(y_val)).^2));
        r2_tst = 1 - sum((y_tst - yh_tst).^2) / max(eps, sum((y_tst - mean(y_tst)).^2));
        s1 = scatter(y_trn, yh_trn, 12, C(1,:), 'filled', 'MarkerFaceAlpha', 0.6);
        s2 = scatter(y_val, yh_val, 12, C(2,:), 'filled', 'MarkerFaceAlpha', 0.6);
        s3 = scatter(y_tst, yh_tst, 12, C(3,:), 'filled', 'MarkerFaceAlpha', 0.8);
        mn = min([Ytrg(o,:), Yhat_all(o,:)], [], 'all');
        mx = max([Ytrg(o,:), Yhat_all(o,:)], [], 'all');
        plot([mn mx], [mn mx], 'k--', 'LineWidth', 1.2);
        xlabel('Measured [m/s]', 'FontSize', label_fntsz);
        ylabel('Model [m/s]', 'FontSize', label_fntsz);
        if o==1
            title(sprintf('Left Chain Set Velocity - %s', bestOptim), 'FontSize', title_fntsz);
        else
            title(sprintf('Right Chain Set Velocity - %s', bestOptim), 'FontSize', title_fntsz);
        end
        applyCosmetics(gca);
        leg1 = sprintf('Train: R^2_{terminal policy} = %.4f, RMSE_{terminal policy} = %.4f', r2_trn, rmse_trn);
        leg2 = sprintf('Val: R^2_{terminal policy} = %.4f, RMSE_{terminal policy} = %.4f',   r2_val, rmse_val);
        leg3 = sprintf('Test: R^2_{terminal policy} = %.4f, RMSE_{terminal policy} = %.4f',  r2_tst, rmse_tst);
        legend([s1 s2 s3], {leg1, leg2, leg3}, ...
               'Location', 'best', 'Box', 'on', 'FontSize', legend_fntsz-2);
    end
end

% Save figure locally
figName = sprintf('terminal_%s_data.fig',bestOptim);
savefig(gcf, figName);

%% ---------- Console assessment ----------
fprintf('\n=== Optimizer sweep summary (hidden=%d, tf=%s) ===\n', hiddenSize, hiddenTF);
T = table(names(:), RMSEm.train, RMSEm.val, RMSEm.test, R2m.train, R2m.val, R2m.test, Tmean, ...
    'VariableNames', {'optimizer','RMSE_train','RMSE_val','RMSE_test','R2_train','R2_val','R2_test','trainTime_s'});
disp(T);
fprintf('Selected: %s  |  mean val RMSE=%.4g  |  time=%.2fs  |  params=%d\n', ...
    bestOptim, RMSEm.val(bestIdx), Tmean(bestIdx), paramCount);

%% ---------- Export best net as matrix-only function ----------
if ~isempty(bestModel.net)
    fname = sprintf('terminal_nn1layer_best_%s.m', bestOptim);
    % Generate function
    genFunction(bestModel.net, fname(1:end-2), 'MatrixOnly','yes');
    disp(['Generated function: ' fname]);
end
