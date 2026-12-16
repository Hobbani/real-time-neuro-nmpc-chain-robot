%% WP05: leakage-controlled split, train-only normalisation and matched students
% Author: Hobbani
%
% For each teacher (Nested-NMPC, Terminal-NMPC) the same student is trained:
% one hidden layer, 50 radbas neurons, trainlm, 10 seeds (seed rule of Table 3,
% s = 1000 + 13*rep + 1), inputs [dist_to_goal, e_theta, v_L, v_R] with the
% filtered measured chain velocities, as in the deployed network.
%
% Two protocols, same seeds:
%   O  original:  sample-wise random split 70/15/15 of all samples, min-max
%                 scaling fitted on all samples (as in Sec. 3.3 / Table 3)
%   L  leakage-controlled:
%       - the long DoE run of each data set is cut at the waypoint switches
%         into n_blocks blocks of consecutive legs; a fixed permutation assigns
%         them to training / validation / test (n_train / n_val / n_test blocks);
%         guard_s seconds are dropped on both sides of every boundary between
%         blocks of different subsets
%       - the short scenario runs are not used for training or selection at all
%         and are evaluated as held-out runs
%       - min-max scaling fitted on the training blocks only, reused for the
%         validation and test data (values outside [-1,1] are kept and counted)
%       - no data-dependent processing inside the network (processFcns empty),
%         so nothing is fitted on validation or test data
%   M  matched students: as L, but the short scenario runs are added to the
%      training set (same data coverage as the deployed network); scaling
%      fitted on this training set; validation and test blocks as in L
% External test for all protocols: the 20 outdoor runs of the same teacher
% from 29 Nov 2026 (replay as in WP03: inputs one cycle before the command,
% goal_reached false, non-zero command, output clipped to +-0.4 m/s).
%
% The selected (matched) student of protocol M is the seed with the lowest
% validation RMSE. It is exported with genFunction for the WP03 simulation.
%
% Outputs in out_folder:
%   WP05_results.mat         all metrics and the trained networks
%   WP05_per_seed.csv        one row per teacher, protocol, seed and test set
%   WP05_summary.csv         mean +- SD over seeds
%   WP05_replay_matched.csv  matched students on both teachers' Nov states
%   Table_WP05.tex           table for Sec. 3.3
%   matched_nested_student.m, matched_terminal_student.m, WP05_matched_norm.mat
%
% MATLAB R2024b, Deep Learning Toolbox. Run from this folder.

clear; clc; close all;

%% ---------- CONFIG ----------
repo        = fullfile("..");
out_folder  = "WP05_out";
nov_cache   = fullfile(repo, "0_8_Real_World_Tests", "WP03_2026-11-29", "cache");
teachers    = ["Nested", "Terminal"];
data_files  = [fullfile(repo, "0_1_Measurements_Nested", "nested_nmpc_training.mat"), ...
               fullfile(repo, "0_2_Measurements_Terminal", "terminal_nmpc_training.mat")];
nov_mode    = [4 3];                          % ctrl mode of each teacher in the Nov bags
input_keys  = ["dist_to_goal","e_theta","v_L","v_R"];
target_keys = ["left_ctrl_vel_set","right_ctrl_vel_set"];

hiddenSize  = 50;  hiddenTF = 'radbas';  trainFcn = 'trainlm';
numRepeats  = 10;  if ~isempty(getenv("WP05_REPS")), numRepeats = str2double(getenv("WP05_REPS")); end
seedOf      = @(rep) 1000 + 13*rep + 1;      % io = 1 (trainlm) in Table 3
maxEpochs   = 2000; earlyStopFail = 12; minGrad = 1e-9;

n_blocks    = 20;  n_train = 14;  n_val = 3;  n_test = 3;
perm_seed   = 2026;
guard_s     = 2.0; dT = 0.1;  guard_n = round(guard_s/dT);
v_max       = 0.4; lag_samples = 1;

if ~exist(out_folder, "dir"), mkdir(out_folder); end

%% ---------- Nov 2026 field runs (cache of the WP03 script) ----------
nov = loadNovRuns(nov_cache, lag_samples);
fprintf("Nov 2026 runs: %d Terminal, %d Nested\n", sum([nov.mode]==3), sum([nov.mode]==4));

%% ---------- MAIN LOOP ----------
rows = {};
res  = struct();
for it = 1:numel(teachers)
    tname = teachers(it);
    S = load(data_files(it), "train_table");  T = S.train_table;
    X = table2array(T(:, input_keys));  Y = table2array(T(:, target_keys));
    src = T.source_idx;
    counts = accumarray(src, 1);
    [~, doe] = max(counts);
    short_runs = setdiff(unique(src).', doe);
    fprintf("\n===== %s teacher: N = %d, DoE run = source %d (%d samples, %.0f %%) =====\n", ...
        tname, numel(src), doe, counts(doe), 100*counts(doe)/numel(src));

    % ----- leg blocks of the DoE run -----
    iD   = find(src == doe);
    xs = T.x_set(iD); ys = T.y_set(iD);
    legStart = [true; abs(diff(xs)) + abs(diff(ys)) > 1e-6];
    leg  = cumsum(legStart);  nLeg = leg(end);
    edges = round(linspace(0, nLeg, n_blocks + 1));
    blk  = discretize(leg, edges + 0.5);                       % 1..n_blocks
    rng(perm_seed);  p = randperm(n_blocks);
    role = zeros(1, n_blocks);                                 % 1 train, 2 val, 3 test
    role(p(1:n_train)) = 1; role(p(n_train+1:n_train+n_val)) = 2; role(p(n_train+n_val+1:end)) = 3;
    sub = role(blk).';
    keepD = true(size(iD));
    for b = 1:n_blocks
        ib = find(blk == b);
        if b > 1        && role(b-1) ~= role(b), keepD(ib(1:min(guard_n, numel(ib)))) = false; end
        if b < n_blocks && role(b+1) ~= role(b), keepD(ib(max(1, end-guard_n+1):end)) = false; end
    end
    idxTr = iD(keepD & sub == 1); idxVa = iD(keepD & sub == 2); idxTe = iD(keepD & sub == 3);
    fprintf("  %d legs, %d blocks; train/val/test blocks: %s | %s | %s\n", nLeg, n_blocks, ...
        mat2str(find(role==1)), mat2str(find(role==2)), mat2str(find(role==3)));
    fprintf("  samples train/val/test (after %.0f s guards): %d / %d / %d, dropped %d\n", ...
        guard_s, numel(idxTr), numel(idxVa), numel(idxTe), sum(~keepD));

    % ----- scalers -----
    scO = fitScaler(X);                  % original: all samples
    scL = fitScaler(X(idxTr, :));        % leakage-controlled: training blocks only
    XnO = applyScaler(X, scO);  XnL = applyScaler(X, scL);
    oorTe = mean(any(abs(XnL(idxTe,:)) > 1, 2));
    oorSh = mean(any(abs(XnL(ismember(src, short_runs),:)) > 1, 2));
    NV = nov([nov.mode] == nov_mode(it));
    Xnov = vertcat(NV.X); Unov = vertcat(NV.U);
    oorNv = mean(any(abs(applyScaler(Xnov, scL)) > 1, 2));
    fprintf("  inputs outside [-1,1] under the train-only scaling: test %.2f %%, short runs %.2f %%, Nov %.2f %%\n", ...
        100*oorTe, 100*oorSh, 100*oorNv);
    fprintf("  scaling  min all: %s  min train: %s\n", mat2str(scO.min, 4), mat2str(scL.min, 4));
    fprintf("           max all: %s  max train: %s\n", mat2str(scO.max, 4), mat2str(scL.max, 4));

    iS  = ismember(src, short_runs);
    scM = fitScaler(X([idxTr; find(iS)], :));   % matched students: training blocks + short runs
    nets = struct("O", {cell(1,numRepeats)}, "L", {cell(1,numRepeats)}, "M", {cell(1,numRepeats)});
    valRMSE_L = nan(1, numRepeats);  valRMSE_M = nan(1, numRepeats);
    for rep = 1:numRepeats
        seed = seedOf(rep);

        % ---------- protocol O (original) ----------
        rng(seed);
        net = fitnet(hiddenSize, trainFcn);
        net = setCommon(net, hiddenTF, maxEpochs, earlyStopFail, minGrad);
        net.divideMode = 'sample';
        net.divideParam.trainRatio = 0.70; net.divideParam.valRatio = 0.15; net.divideParam.testRatio = 0.15;
        [net, tr] = train(net, XnO.', Y.', 'useGPU', 'no');
        Yh = net(XnO.').';
        rows = addRow(rows, tname, "O", seed, "train", Y(tr.trainInd,:), Yh(tr.trainInd,:));
        rows = addRow(rows, tname, "O", seed, "val",   Y(tr.valInd,:),   Yh(tr.valInd,:));
        rows = addRow(rows, tname, "O", seed, "test",  Y(tr.testInd,:),  Yh(tr.testInd,:));
        rows = addNov(rows, tname, "O", seed, net, scO, NV, v_max);
        nets.O{rep} = struct("net", net, "tr", tr, "sc", scO);

        % ---------- protocol L (leakage-controlled) ----------
        rng(seed);
        net = fitnet(hiddenSize, trainFcn);
        net = setCommon(net, hiddenTF, maxEpochs, earlyStopFail, minGrad);
        net.inputs{1}.processFcns  = {};
        net.outputs{2}.processFcns = {};
        idxUse = [idxTr; idxVa; idxTe];
        net.divideFcn = 'divideind';
        net.divideParam.trainInd = 1:numel(idxTr);
        net.divideParam.valInd   = numel(idxTr) + (1:numel(idxVa));
        net.divideParam.testInd  = numel(idxTr) + numel(idxVa) + (1:numel(idxTe));
        [net, tr] = train(net, XnL(idxUse,:).', Y(idxUse,:).', 'useGPU', 'no');
        Yh = net(XnL.').';
        rows = addRow(rows, tname, "L", seed, "train", Y(idxTr,:), Yh(idxTr,:));
        rows = addRow(rows, tname, "L", seed, "val",   Y(idxVa,:), Yh(idxVa,:));
        rows = addRow(rows, tname, "L", seed, "test",  Y(idxTe,:), Yh(idxTe,:));
        iS = ismember(src, short_runs);
        rows = addRow(rows, tname, "L", seed, "short runs", Y(iS,:), Yh(iS,:));
        rows = addNov(rows, tname, "L", seed, net, scL, NV, v_max);
        valRMSE_L(rep) = sqrt(mean((Y(idxVa,:) - Yh(idxVa,:)).^2, "all"));
        nets.L{rep} = struct("net", net, "tr", tr, "sc", scL);

        % ---------- protocol M (matched students): L plus the short runs in training ----------
        rng(seed);
        net = fitnet(hiddenSize, trainFcn);
        net = setCommon(net, hiddenTF, maxEpochs, earlyStopFail, minGrad);
        net.inputs{1}.processFcns  = {};
        net.outputs{2}.processFcns = {};
        idxTrM = [idxTr; find(iS)];
        XnM = applyScaler(X, scM);
        idxUse = [idxTrM; idxVa; idxTe];
        net.divideFcn = 'divideind';
        net.divideParam.trainInd = 1:numel(idxTrM);
        net.divideParam.valInd   = numel(idxTrM) + (1:numel(idxVa));
        net.divideParam.testInd  = numel(idxTrM) + numel(idxVa) + (1:numel(idxTe));
        [net, tr] = train(net, XnM(idxUse,:).', Y(idxUse,:).', 'useGPU', 'no');
        Yh = net(XnM.').';
        rows = addRow(rows, tname, "M", seed, "train", Y(idxTrM,:), Yh(idxTrM,:));
        rows = addRow(rows, tname, "M", seed, "val",   Y(idxVa,:),  Yh(idxVa,:));
        rows = addRow(rows, tname, "M", seed, "test",  Y(idxTe,:),  Yh(idxTe,:));
        rows = addNov(rows, tname, "M", seed, net, scM, NV, v_max);
        valRMSE_M(rep) = sqrt(mean((Y(idxVa,:) - Yh(idxVa,:)).^2, "all"));
        nets.M{rep} = struct("net", net, "tr", tr, "sc", scM);
        fprintf("  seed %d: O/L/M done, val RMSE L = %.4f, M = %.4f\n", seed, valRMSE_L(rep), valRMSE_M(rep));
    end
    [~, best] = min(valRMSE_M);
    fprintf("  matched student: seed %d (lowest validation RMSE under M)\n", seedOf(best));
    res.(tname) = struct("nets", nets, "best", best, "bestSeed", seedOf(best), "scL", scL, "scO", scO, ...
        "scM", scM, "idxTr", idxTr, "idxVa", idxVa, "idxTe", idxTe, "short_runs", short_runs, "doe", doe, ...
        "role", role, "oor", [oorTe oorSh oorNv], "valRMSE_L", valRMSE_L, "valRMSE_M", valRMSE_M);
end

%% ---------- TABLES ----------
P = cell2table(vertcat(rows{:}), "VariableNames", ...
    ["teacher","protocol","seed","set","n","rmse_L","rmse_R","mae_L","mae_R","r2_L","r2_R"]);
writetable(P, fullfile(out_folder, "WP05_per_seed.csv"));

G = groupsummary(P, ["teacher","protocol","set"], ["mean","std"], ...
    ["n","rmse_L","rmse_R","mae_L","mae_R","r2_L","r2_R"]);
writetable(G, fullfile(out_folder, "WP05_summary.csv"));

fprintf("\n=== WP05 summary (mean +- SD over %d seeds) ===\n", numRepeats);
fprintf("teacher   prot set          n      RMSE_L           RMSE_R           MAE_L   MAE_R   R2_L    R2_R\n");
for r = 1:height(G)
    fprintf("%-9s %-4s %-12s %6.0f  %.4f+-%.4f  %.4f+-%.4f  %.4f  %.4f  %.4f  %.4f\n", ...
        G.teacher(r), G.protocol(r), G.set(r), G.mean_n(r), G.mean_rmse_L(r), G.std_rmse_L(r), ...
        G.mean_rmse_R(r), G.std_rmse_R(r), G.mean_mae_L(r), G.mean_mae_R(r), G.mean_r2_L(r), G.mean_r2_R(r));
end

%% ---------- MATCHED STUDENTS: export and cross-replay on the Nov states ----------
fn = ["matched_nested_student", "matched_terminal_student"];
for it = 1:2
    B = res.(teachers(it));
    genFunction(B.nets.M{B.best}.net, fullfile(out_folder, fn(it)), 'MatrixOnly', 'yes');
end
XminN = res.Nested.scM.min;  XmaxN = res.Nested.scM.max;
XminT = res.Terminal.scM.min; XmaxT = res.Terminal.scM.max;
save(fullfile(out_folder, "WP05_matched_norm.mat"), "XminN", "XmaxN", "XminT", "XmaxT");

CR = {};
for it = 1:2
    B = res.(teachers(it)); net = B.nets.M{B.best}.net;
    for m = [4 3]
        NV = nov([nov.mode] == m);
        for k = 1:numel(NV)
            U = min(max(net(applyScaler(NV(k).X, B.scM).').', -v_max), v_max);
            mm = metrics(NV(k).U, U);
            CR(end+1, :) = {"matched " + teachers(it), modeName(m), NV(k).scenario, numel(NV(k).U(:,1)), ...
                mm(1), mm(2), mm(5), mm(6)}; %#ok<SAGROW>
        end
        Xa = vertcat(NV.X); Ua = vertcat(NV.U);
        U = min(max(net(applyScaler(Xa, B.scM).').', -v_max), v_max);
        mm = metrics(Ua, U);
        fprintf("matched %-8s on %-8s states (pooled, n=%d): RMSE %.4f / %.4f m/s, R2 %.3f / %.3f\n", ...
            teachers(it), modeName(m), size(Ua,1), mm(1), mm(2), mm(5), mm(6));
    end
end
% deployed network on the same states, for reference
D = load(fullfile(repo, "0_1_Measurements_Nested", "nested_nmpc_training_norm.mat"), "Xmin", "Xmax");
addpath(fullfile(repo, "0_1_Measurements_Nested"));
for m = [4 3]
    NV = nov([nov.mode] == m);
    Xa = vertcat(NV.X); Ua = vertcat(NV.U);
    U = min(max(nn1layer_best_trainlm((2*(Xa - D.Xmin)./(D.Xmax - D.Xmin) - 1).').', -v_max), v_max);
    mm = metrics(Ua, U);
    fprintf("deployed         on %-8s states (pooled, n=%d): RMSE %.4f / %.4f m/s, R2 %.3f / %.3f\n", ...
        modeName(m), size(Ua,1), mm(1), mm(2), mm(5), mm(6));
end
CRt = cell2table(CR, "VariableNames", ["student","states_of","scenario","n","rmse_L","rmse_R","r2_L","r2_R"]);
writetable(CRt, fullfile(out_folder, "WP05_replay_matched.csv"));

save(fullfile(out_folder, "WP05_results.mat"), "res", "P", "G", "CRt", "-v7.3");
writeLatexWP05(fullfile(out_folder, "Table_WP05.tex"), G);
fprintf("\nDone. Results in %s\n", out_folder);

%% ===================== FUNCTIONS =====================
function net = setCommon(net, tf, ep, mf, mg)
    net.performFcn = 'mse';
    net.trainParam.epochs = ep; net.trainParam.max_fail = mf; net.trainParam.min_grad = mg;
    net.trainParam.showWindow = false; net.trainParam.showCommandLine = false;
    net.layers{1}.transferFcn = tf;
end

function sc = fitScaler(X)
    sc.min = min(X, [], 1); sc.max = max(X, [], 1);
    sc.const = (sc.max - sc.min) < 1e-12;          % constant features are mapped to 0
end

function Xn = applyScaler(X, sc)
    rngw = sc.max - sc.min; rngw(sc.const) = 1;
    Xn = 2*(X - sc.min)./rngw - 1;
    Xn(:, sc.const) = 0;
end

function m = metrics(Yt, Yh)
    E = Yt - Yh;
    rmse = sqrt(mean(E.^2, 1)); mae = mean(abs(E), 1);
    r2 = 1 - sum(E.^2, 1)./sum((Yt - mean(Yt, 1)).^2, 1);
    m = [rmse mae r2];
end

function rows = addRow(rows, t, p, seed, set, Yt, Yh)
    m = metrics(Yt, Yh);
    rows{end+1} = {t, p, seed, string(set), size(Yt,1), m(1), m(2), m(3), m(4), m(5), m(6)};
end

function rows = addNov(rows, t, p, seed, net, sc, NV, v_max)
    Xa = vertcat(NV.X); Ua = vertcat(NV.U);
    U = min(max(net(applyScaler(Xa, sc).').', -v_max), v_max);
    rows = addRow(rows, t, p, seed, "Nov 2026", Ua, U);
end

function s = modeName(m)
    if m == 3, s = "Terminal"; elseif m == 4, s = "Nested"; else, s = "Neuro"; end
end

function nov = loadNovRuns(cache, lag)
    f = dir(fullfile(cache, "sc*_auto_nav_ctrl*.mat"));
    nov = struct("scenario", {}, "mode", {}, "X", {}, "U", {});
    for i = 1:numel(f)
        tok = regexp(f(i).name, '^sc(\d+)_auto_nav_ctrl(\d+)_', 'tokens', 'once');
        mode = str2double(tok{2});
        if ~ismember(mode, [3 4]), continue; end
        L = load(fullfile(f(i).folder, f(i).name), "R"); R = L.R;
        n  = numel(R.t);
        dx = R.x_set - R.odom_x; dy = R.y_set - R.odom_y;
        Xf = [hypot(dx, dy), angle(exp(1i*(atan2(dy, dx) - R.odom_theta))), ...
              R.left_motor_vel_f, R.right_motor_vel_f];
        X  = [repmat(Xf(1,:), lag, 1); Xf(1:n-lag, :)];
        U  = [R.left_ctrl_vel_set, R.right_ctrl_vel_set];
        keep = R.goal_reached == 0 & R.do_auto_nav ~= 0 & any(U ~= 0, 2);
        keep(1:lag) = false;
        k = numel(nov) + 1;
        nov(k).scenario = str2double(tok{1}) + 1; nov(k).mode = mode;
        nov(k).X = X(keep, :); nov(k).U = U(keep, :);
    end
end

function writeLatexWP05(fname, G)
    sets = {"O","test","Sample-wise split (original)"; "L","test","Leg-block split, test blocks"; ...
            "L","short runs","Leg-block split, held-out runs"; "M","test","Matched student, test blocks"; ...
            "O","Nov 2026","Field runs, Nov 2026 (original)"; "L","Nov 2026","Field runs, Nov 2026 (leg-block)"; ...
            "M","Nov 2026","Field runs, Nov 2026 (matched)"};
    fid = fopen(fname, "w");
    fprintf(fid, "%% generated by WP05_Split_Normalisation_Retrain.m (mean $\\pm$ SD over 10 seeds)\n");
    for t = ["Nested","Terminal"]
        for s = 1:size(sets,1)
            r = G.teacher == t & G.protocol == sets{s,1} & G.set == sets{s,2};
            if ~any(r), continue; end
            fprintf(fid, "%s & %s & %.4f $\\pm$ %.4f & %.4f $\\pm$ %.4f & %.4f & %.4f & %.3f & %.3f \\\\\n", ...
                t, sets{s,3}, G.mean_rmse_L(r), G.std_rmse_L(r), G.mean_rmse_R(r), G.std_rmse_R(r), ...
                G.mean_mae_L(r), G.mean_mae_R(r), G.mean_r2_L(r), G.mean_r2_R(r));
        end
    end
    fclose(fid);
end
