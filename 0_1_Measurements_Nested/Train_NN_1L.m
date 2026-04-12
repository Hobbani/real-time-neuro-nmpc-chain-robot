%% 1-LAYER NN sweep over hidden size and transfer function
% Author: Hobbani
% Date: 31.03.2026

clear; clc; close all;

% Plot cosmetics
title_fntsz = 18; legend_fntsz = 17; label_fntsz = 16; ticks_fntsz = 16;

% Small helper to apply fonts/ticks quickly
applyCosmetics = @(ax) set(ax, 'FontSize', ticks_fntsz);

%% ===== Load normalized data =====
load("nested_nmpc_training_norm.mat", "Xn", "Y", "scaler", "input_keys", "target_keys");

Xtrn = Xn.';               % [Din x N]
Ytrg = Y.';                % [2 x N]

%% ===== Sweep settings =====
% parpool(16);
rng(42);                                   % reproducibility
sizes = 10:10:100;                         % hidden layer width
tfs   = {'purelin','tansig','logsig','radbas','tribas','hardlim','elliotsig'};

% 'trainlm' --> schnelles training 
% 'trainbr' --> langsames Training aber geeignet für komplizierte Probleme 
% 'trainscg' --> weniger Arbeitsspeicherverbrauch 
% 'trainrp' --> Resilient Backpropagation geeignet für Klassifikationsprobleme
trainFcn = 'trainscg';                     
epochs   = 2000;
div.train = 0.70; div.val = 0.15; div.test = 0.15;

% Preallocate metrics
nS = numel(sizes); nT = numel(tfs);
RMSE.train = nan(nS,nT); RMSE.val = nan(nS,nT); RMSE.test = nan(nS,nT);
R2.train   = nan(nS,nT); R2.val   = nan(nS,nT); R2.test   = nan(nS,nT);
trainTime = nan(nS,nT);

% Keep models & training records
models = cell(nS,nT);
trs    = cell(nS,nT);

% Helpers
avgRMSE = @(E) sqrt(mean(E.^2, 'all'));  % averaged across both outputs
r2score = @(Ytrue,Yhat) 1 - sum((Ytrue-Yhat).^2, 'all') ./ ...
                        max(eps, sum((Ytrue-mean(Ytrue,2)).^2,'all'));

%% ===== Grid search =====
for isz = 1:nS
    h = sizes(isz);
    fprintf('== Hidden size %d ==\n', h);

    for itf = 1:nT
        tfname = tfs{itf};
        fprintf('   -> tf: %s ... ', tfname);

        % Build 1-layer network 
        net = fitnet(h, trainFcn);

        % Splits
        net.divideMode = 'sample';
        net.divideParam.trainRatio = div.train;
        net.divideParam.valRatio   = div.val;
        net.divideParam.testRatio  = div.test;

        % Loss & training params
        net.performFcn          = 'mse';
        net.trainParam.epochs   = epochs;
        net.trainParam.max_fail = 12;
        net.trainParam.min_grad = 1e-9;

        % Use requested hidden transfer function; keep output = purelin
        % Hidden layer is layer{1} for fitnet
        try
            net.layers{1}.transferFcn = tfname;
        catch
            % Unknown/unsupported TF
            warning('Transfer function %s not supported. Skipping.', tfname);
            continue;
        end

        % Guard with try/catch so the grid continues.
        try
            tic;
            [net, tr]           = train(net, Xtrn, Ytrg, 'useGPU', 'yes');
            trainTime(isz,itf)  = toc;
        catch ME
            warning('Training failed for size=%d tf=%s: %s', h, tfname, ME.message);
            continue;
        end

        % Predictions
        Yhat = net(Xtrn);

        trInd = tr.trainInd; vaInd = tr.valInd; teInd = tr.testInd;

        RMSE.train(isz,itf) = avgRMSE(Ytrg(:,trInd) - Yhat(:,trInd));
        RMSE.val(isz,itf)   = avgRMSE(Ytrg(:,vaInd) - Yhat(:,vaInd));
        RMSE.test(isz,itf)  = avgRMSE(Ytrg(:,teInd) - Yhat(:,teInd));

        R2.train(isz,itf)   = r2score(Ytrg(:,trInd), Yhat(:,trInd));
        R2.val(isz,itf)     = r2score(Ytrg(:,vaInd), Yhat(:,vaInd));
        R2.test(isz,itf)    = r2score(Ytrg(:,teInd), Yhat(:,teInd));

        models{isz,itf} = net;
        trs{isz,itf}    = tr;

        fprintf('done. val RMSE=%.4g, val R^2=%.3f\n', RMSE.val(isz,itf), R2.val(isz,itf));
    end
end

%% ===== Pick best =====
[rmse_min_per_tf, idx_size_per_tf] = min(RMSE.val, [], 1, 'omitnan');
[rmse_best, idx_tf] = min(rmse_min_per_tf, [], 2, 'omitnan');

if ~isnan(rmse_best)
    i_best_tf   = idx_tf;
    i_best_size = idx_size_per_tf(i_best_tf);
    best.size   = sizes(i_best_size);
    best.tf     = tfs{i_best_tf};
    best.net    = models{i_best_size, i_best_tf};
    best.tr     = trs{i_best_size, i_best_tf};
    best.RMSE   = struct('train', RMSE.train(i_best_size,i_best_tf), ...
                         'val',   RMSE.val(i_best_size,i_best_tf), ...
                         'test',  RMSE.test(i_best_size,i_best_tf));
    best.R2     = struct('train', R2.train(i_best_size,i_best_tf), ...
                         'val',   R2.val(i_best_size,i_best_tf), ...
                         'test',  R2.test(i_best_size,i_best_tf));
    fprintf('\nBest 1-layer model: size=%d, tf=%s\n', best.size, best.tf);
    fprintf('  RMSE  train=%.4g  val=%.4g  test=%.4g\n', best.RMSE.train, best.RMSE.val, best.RMSE.test);
    fprintf('  R^2   train=%.3f  val=%.3f  test=%.3f\n', best.R2.train, best.R2.val, best.R2.test);
else
    warning('No successful trainings found.');
end

%% ===== Save sweep =====
save('nested_nmpc_nn_1layer_tf_sweep.mat');

%% ===== 3D plots (validation metrics) =====
% Build grids for surf 
[SZ, TF] = meshgrid(sizes, 1:numel(tfs));  
Z_rmse = RMSE.val.';     % [nT x nS]
Z_r2   = R2.val.';       % [nT x nS]

figure('Color','w','Position',[80 80 1200 480]);

% Val RMSE surface
subplot(1,2,1);
surf(SZ, TF, Z_rmse, 'EdgeColor','none'); hold on; grid minor; box on; view(45,30);
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
zlabel('RMSE (val) [m/s]','FontSize',label_fntsz);
title('Validation RMSE vs size & transferFcn','FontSize',title_fntsz);
yticks(1:numel(tfs)); yticklabels(tfs); xlim([min(sizes) max(sizes)]);
cb1 = colorbar; set(cb1,'FontSize',ticks_fntsz);
applyCosmetics(gca);

% Highlight best 
if exist('best','var') && ~isempty(best.net)
    [~, tf_idx]   = ismember(best.tf, tfs);
    [~, size_idx] = ismember(best.size, sizes);
    plot3(best.size, tf_idx, RMSE.val(size_idx, tf_idx), 'kp', 'MarkerFaceColor','y', 'MarkerSize',12);
    text(best.size, tf_idx, RMSE.val(size_idx, tf_idx), '  best', 'FontWeight','bold','FontSize',ticks_fntsz);
end

% Val R^2 surface
subplot(1,2,2);
surf(SZ, TF, Z_r2, 'EdgeColor','none'); hold on; grid minor; box on; view(45,30);
xlabel('Hidden units','FontSize',label_fntsz);
ylabel('Transfer function','FontSize',label_fntsz);
zlabel('R^2 (val)','FontSize',label_fntsz);
title('Validation R^2 vs size & transferFcn','FontSize',title_fntsz);
yticks(1:numel(tfs)); yticklabels(tfs);
zlim([0 1]); xlim([min(sizes) max(sizes)]);
cb2 = colorbar; set(cb2,'FontSize',ticks_fntsz);
applyCosmetics(gca);

if exist('best','var') && ~isempty(best.net)
    [~, tf_idx]   = ismember(best.tf, tfs);
    [~, size_idx] = ismember(best.size, sizes);
    plot3(best.size, tf_idx, R2.val(size_idx, tf_idx), 'kp', 'MarkerFaceColor','y', 'MarkerSize',12);
end

%% ===== Per-output parity for best model  =====
if exist('best','var') && ~isempty(best.net)
    N = size(Ytrg,2);
    trn = best.tr.trainInd(:).'; trn = trn(trn>=1 & trn<=N);
    val = best.tr.valInd(:).';   val = val(val>=1 & val<=N);
    tst = best.tr.testInd(:).';  tst = tst(tst>=1 & tst<=N);

    % Predictions
    Yhat_all = best.net(Xtrn);
    C = lines(3); 

    figure('Color','w','Position',[100 100 980 420]);

    for o = 1:size(Ytrg,1)
        subplot(1,2,o); hold on; grid minor; axis equal;
        s1 = scatter(Ytrg(o,trn), Yhat_all(o,trn), 12, C(1,:), 'filled', 'MarkerFaceAlpha', 0.6);
        s2 = scatter(Ytrg(o,val), Yhat_all(o,val), 12, C(2,:), 'filled', 'MarkerFaceAlpha', 0.6);
        s3 = scatter(Ytrg(o,tst), Yhat_all(o,tst), 12, C(3,:), 'filled', 'MarkerFaceAlpha', 0.8);
        mn = min([Ytrg(o,:), Yhat_all(o,:)], [], 'all');
        mx = max([Ytrg(o,:), Yhat_all(o,:)], [], 'all');
        plot([mn mx],[mn mx],'k--','LineWidth',1.2);
        xlabel('Measured [m/s]','FontSize',label_fntsz);
        ylabel('Model [m/s]','FontSize',label_fntsz);
        title(sprintf('Output %d parity: size=%d, tf=%s', o, best.size, best.tf), ...
              'FontSize', title_fntsz);
        applyCosmetics(gca);
        if o == 1
            lg = legend([s1 s2 s3], {'Train','Validation','Test'}, ...
                'Location','best','Box','on','FontSize',legend_fntsz);
        end
    end
end

%% === Export best net as matrix-only function ===
net = best.net;
% Generate a single-file, matrix-only inference function
genFunction(net, 'nn1layer_best', 'MatrixOnly','yes');
disp('Generated nn1layer_best.m');