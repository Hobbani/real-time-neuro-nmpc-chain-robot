%% WP06: residual statistics and robustness of the AICc/BIC ranking
% Author: Hobbani
%
% A) Identify the networks: the model behind Fig. 3 (Residual_Analysis.m: best
%    validation RMSE of the trainscg sweep), the C_alpha winner of Fig. 5 and
%    the deployed network (nn1layer_best_trainlm.m) in the optimizer study.
% B) Residual statistics on the validation samples: moments (Pearson kurtosis,
%    Gaussian = 3), percentiles of |r|, exceedances of 3 sigma, share of the
%    squared error carried by the largest 1 % of the residuals.
% C) Serial correlation: residuals of every run in time order, autocorrelation
%    up to lag 50 (5 s), integrated autocorrelation time tau and effective
%    sample size n_eff = n / tau. Share of validation samples whose direct
%    neighbour in time is a training sample (sample-wise split).
% D) Ranking sensitivity over the 70 networks of the sweep: Gaussian criteria
%    with n (as in the paper) and with n_eff, Laplace criteria (MAE instead of
%    RMSE) with n and n_eff. Rank of 50 radbas under every variant.
% E) Where the large errors sit: residual RMSE of the deployed network over
%    distance to goal and heading error, (a) on its validation samples, (b) on
%    the 20 Nested-NMPC field runs of 29 Nov 2026 (WP03 replay), with the bins
%    that hold no training sample marked.
%
% Outputs in out_folder: WP06_console summary (stdout), WP06_rank_sensitivity.csv,
% WP06_tail_stats.csv, WP06_heading_classes.csv, Fig_WP06_ResidualMap.{png,pdf,fig}
% MATLAB R2024b, Deep Learning + Statistics Toolbox. Run from this folder.

clear; clc; close all;

repo       = fullfile("..");
meas       = fullfile(repo, "0_1_Measurements_Nested");
out_folder = "WP06_out";
nov_cache  = fullfile(repo, "0_8_Real_World_Tests", "WP03_2026-11-29", "cache");
alpha      = 0.5;  maxLag = 50;  v_max = 0.4;  lag_samples = 1;
title_fntsz = 18; label_fntsz = 16; ticks_fntsz = 14;
if ~exist(out_folder, "dir"), mkdir(out_folder); end
addpath(meas);

%% ---------- data ----------
D  = load(fullfile(meas, "nested_nmpc_training_norm.mat"), "Xn", "Y", "Xmin", "Xmax");
TT = load(fullfile(meas, "nested_nmpc_training.mat"), "train_table");  T = TT.train_table;
Xn = D.Xn.';  Y = D.Y.';  N = size(Y, 2);
src = T.source_idx;  dist = T.dist_to_goal;  eth = abs(T.e_theta);
assert(N == height(T), "data sets differ in length");

%% ===================== A: which network is which =====================
SW = load(fullfile(meas, "nested_nmpc_nn_1layer_tf_sweep.mat"), "sizes", "tfs", "RMSE", "models", "trs");
OP = load(fullfile(meas, "nested_nmpc_nn_1layer_optims.mat"), "bestModels", "optims");
sizes = SW.sizes; tfs = SW.tfs; nS = numel(sizes); nT = numel(tfs);
Din = 4; Dout = 2;
kOf = @(H) H*(Din + 1) + Dout*(H + 1);

[rmin_tf, isz_tf] = min(SW.RMSE.val, [], 1, "omitnan");
[~, itF3] = min(rmin_tf);  isF3 = isz_tf(itF3);
fprintf("Fig. 3 model (best sweep val RMSE): %d %s\n", sizes(isF3), tfs{itF3});

Ydep = nn1layer_best_trainlm(Xn);
bmDep = 0;
for j = 1:numel(OP.bestModels)
    if isempty(OP.bestModels(j).net), continue; end
    d = max(abs(OP.bestModels(j).net(Xn) - Ydep), [], "all");
    if d < 1e-6, bmDep = j; fprintf("Deployed network = bestModels(%d): %s, seed %d (max diff %.1e)\n", ...
            j, OP.bestModels(j).optim, OP.bestModels(j).seed, d); break; end
end
if bmDep == 0, warning("deployed network not found among bestModels"); end

%% ===================== B/C: residual statistics =====================
cases = struct("name", {}, "Yhat", {}, "valInd", {}, "trainInd", {});
cases(1).name = sprintf("Fig3_%d_%s", sizes(isF3), tfs{itF3});
cases(1).Yhat = SW.models{isF3, itF3}(Xn);
cases(1).valInd = SW.trs{isF3, itF3}.valInd;  cases(1).trainInd = SW.trs{isF3, itF3}.trainInd;
idx50 = find(sizes == 50); itRad = find(strcmp(tfs, "radbas"));
cases(2).name = "sweep_50_radbas";
cases(2).Yhat = SW.models{idx50, itRad}(Xn);
cases(2).valInd = SW.trs{idx50, itRad}.valInd; cases(2).trainInd = SW.trs{idx50, itRad}.trainInd;
if bmDep > 0
    cases(3).name = "deployed";
    cases(3).Yhat = Ydep;
    cases(3).valInd = OP.bestModels(bmDep).tr.valInd; cases(3).trainInd = OP.bestModels(bmDep).tr.trainInd;
end

TS = table();
for c = 1:numel(cases)
    C = cases(c);  v = C.valInd;
    for o = 1:2
        r = Y(o, v) - C.Yhat(o, v);
        a = abs(r); s = std(r);
        srt = sort(r.^2, "descend"); top = ceil(0.01*numel(srt));
        row = table(string(C.name), o, numel(r), mean(r), s, skewness(r), kurtosis(r), ...
            prctile(a, 50), prctile(a, 90), prctile(a, 95), prctile(a, 99), prctile(a, 99.9), max(a), ...
            100*mean(a > 3*s), 100*sum(srt(1:top))/sum(srt), ...
            'VariableNames', ["model","output","n","mean","sd","skew","kurt","p50","p90","p95","p99","p999","max", ...
                              "pct_gt_3sd","sse_share_top1pct"]);
        TS = [TS; row]; %#ok<AGROW>
    end
end
writetable(TS, fullfile(out_folder, "WP06_tail_stats.csv"));
fprintf("\n=== B: validation residuals (|r| percentiles in m/s; Gaussian: 0.27 %% beyond 3 sd) ===\n");
disp(TS);

fprintf("\n=== C: serial correlation of the residuals (all samples, per run, time order) ===\n");
tau = nan(1, numel(cases));
for c = 1:numel(cases)
    [rho, tau(c)] = residualACF(Y - cases(c).Yhat, src, maxLag);
    nv = 2*numel(cases(c).valInd);
    fprintf("%-18s rho(1)=%.3f rho(5)=%.3f rho(10)=%.3f rho(20)=%.3f  tau=%.1f samples  n=%d -> n_eff=%.0f\n", ...
        cases(c).name, rho(1), rho(5), rho(10), rho(20), tau(c), nv, nv/tau(c));
end
% neighbours of validation samples (sample-wise split)
c = numel(cases); isTr = false(1, N); isTr(cases(c).trainInd) = true;
v = cases(c).valInd; sameRunPrev = [false, src(2:end).' == src(1:end-1).'];
sameRunNext = [src(1:end-1).' == src(2:end).', false];
nb = (sameRunPrev(v) & isTr(max(v-1,1))) | (sameRunNext(v) & isTr(min(v+1,N)));
fprintf("Validation samples of '%s' with a training sample 0.1 s before or after: %.1f %%\n", ...
    cases(c).name, 100*mean(nb));

%% ===================== D: ranking sensitivity =====================
fprintf("\n=== D: ranking of the 70 sweep networks ===\n");
G = nan(nS, nT); Lp = nan(nS, nT); NV = nan(nS, nT); K = nan(nS, nT); TAU = nan(nS, nT);
for isz = 1:nS
    for itf = 1:nT
        net = SW.models{isz, itf}; tr = SW.trs{isz, itf};
        if isempty(net) || isempty(tr) || isnan(SW.RMSE.val(isz, itf)), continue; end
        Yh = net(Xn); E = Y - Yh; v = tr.valInd;
        G(isz, itf)  = sqrt(mean(E(:, v).^2, "all"));
        Lp(isz, itf) = mean(abs(E(:, v)), "all");
        NV(isz, itf) = 2*numel(v);  K(isz, itf) = kOf(sizes(isz));
        [~, TAU(isz, itf)] = residualACF(E, src, maxLag);
    end
end
fprintf("max |RMSE recomputed - stored| = %.2e\n", max(abs(G - SW.RMSE.val), [], "all"));
variants = ["Gaussian, n (paper)", "Gaussian, n_eff", "Laplace, n", "Laplace, n_eff"];
Rk = table(); best3 = strings(numel(variants), 1);
for iv = 1:numel(variants)
    switch iv
        case 1, fit = 2*log(G);  n = NV;
        case 2, fit = 2*log(G);  n = NV./TAU;
        case 3, fit = 2*log(Lp); n = NV;
        case 4, fit = 2*log(Lp); n = NV./TAU;
    end
    aicc = n.*fit + 2*K + 2*K.*(K+1)./max(n - K - 1, eps);
    aicc(n - K - 1 <= 0) = NaN;
    bic  = n.*fit + K.*log(n);
    Cm = alpha*norm01(aicc) + (1-alpha)*norm01(bic);
    [~, ord] = sort(Cm(:), "ascend", "MissingPlacement", "last");
    rankMat = nan(nS, nT); rankMat(ord) = 1:numel(ord);
    names = arrayfun(@(i) sprintf("%d %s", sizes(mod(i-1,nS)+1), tfs{floor((i-1)/nS)+1}), ord(1:3), "UniformOutput", false);
    best3(iv) = strjoin(string(names), ", ");
    Rk = [Rk; table(variants(iv), rankMat(idx50, itRad), best3(iv), ...
        'VariableNames', ["variant","rank_50_radbas","top3"])]; %#ok<AGROW>
end
disp(Rk);
writetable(Rk, fullfile(out_folder, "WP06_rank_sensitivity.csv"));
fprintf("tau over the 70 networks: median %.1f, range %.1f to %.1f samples\n", ...
    median(TAU(:), "omitnan"), min(TAU(:)), max(TAU(:)));

%% ===================== E: where the large errors sit =====================
dEdges = [0 0.3 0.5 1 2 3 5 10 30];
eEdges = [0 0.05 0.1 0.2 0.4 0.6 0.8 1.2 1.6 2.0 pi+1e-9];
c  = numel(cases); v = cases(c).valInd;
Ev = (Y(:, v) - cases(c).Yhat(:, v)).';
[RMv, Nv] = binRMSE(dist(v), eth(v), Ev, dEdges, eEdges);
[~, Ntrain] = binRMSE(dist(cases(c).trainInd), eth(cases(c).trainInd), ...
    zeros(numel(cases(c).trainInd), 2), dEdges, eEdges);

nov = loadNovNested(nov_cache, lag_samples);
Xa = vertcat(nov.X); Ua = vertcat(nov.U);
Ua_hat = min(max(nn1layer_best_trainlm((2*(Xa - D.Xmin)./(D.Xmax - D.Xmin) - 1).').', -v_max), v_max);
En = Ua - Ua_hat;
[RMn, Nn] = binRMSE(Xa(:,1), abs(Xa(:,2)), En, dEdges, eEdges);

% heading-error classes (pooled over both chains)
cls = [0 0.1 0.6 1.2 pi+1e-9];
HC = table();
for s = ["validation", "Nov 2026"]
    if s == "validation", e = eth(v); E = Ev; else, e = abs(Xa(:,2)); E = En; end
    sse = sum(E.^2, 2);
    for k = 1:numel(cls)-1
        m = e >= cls(k) & e < cls(k+1);
        HC = [HC; table(s, sprintf("%.1f-%.1f", cls(k), min(cls(k+1), pi)), 100*mean(m), ...
            sqrt(mean(E(m,:).^2, "all")), 100*sum(sse(m))/sum(sse), ...
            'VariableNames', ["set","abs_e_theta_rad","pct_samples","rmse","pct_sse"])]; %#ok<AGROW>
    end
    near = (s == "validation")*1;  %#ok<NASGU>
end
dd = [dist(v); Xa(:,1)]; %#ok<NASGU>
writetable(HC, fullfile(out_folder, "WP06_heading_classes.csv"));
fprintf("\n=== E: deployed network by heading-error class ===\n"); disp(HC);
for s = ["validation", "Nov 2026"]
    if s == "validation", d = dist(v); E = Ev; else, d = Xa(:,1); E = En; end
    m = d < 0.5;
    fprintf("%s: within 0.5 m of the goal %.1f %% of samples, RMSE %.4f vs %.4f elsewhere\n", s, ...
        100*mean(m), sqrt(mean(E(m,:).^2, "all")), sqrt(mean(E(~m,:).^2, "all")));
end
outside = Nn > 0 & Ntrain == 0;
fprintf("Nov samples in bins without training data: %.2f %%\n", 100*sum(Nn(outside))/sum(Nn(:)));
rareTr = Ntrain > 0 & Ntrain < 50;
fprintf("Validation samples in rare bins (<50 training samples): %.2f %%, their share of the SSE: %.1f %%\n", ...
    100*sum(Nv(rareTr))/sum(Nv(:)), 100*sum((RMv(rareTr).^2).*Nv(rareTr), "omitnan")/sum((RMv(:).^2).*Nv(:), "omitnan"));

% ---------- figure ----------
f = figure("Color", "w", "Position", [50 50 1800 700]);
tl = tiledlayout(f, 1, 2, "TileSpacing", "compact", "Padding", "compact");
cmax = max([RMv(:); RMn(:)], [], "omitnan");
panels = {RMv, Nv, "(a) Validation samples (training data set)"; RMn, Nn, "(b) Field runs, Campaign 2 (Nested-NMPC states)"};
for p = 1:2
    ax = nexttile(tl); hold(ax, "on");
    Z = panels{p,1}; Z(panels{p,2} < 5) = NaN;
    imagesc(ax, 1:numel(dEdges)-1, 1:numel(eEdges)-1, Z.', "AlphaData", ~isnan(Z.'));
    set(ax, "Color", [0.92 0.92 0.92]);
    colormap(ax, parula); clim(ax, [0 cmax]); axis(ax, "xy", "tight");
    for i = 1:numel(dEdges)-1
        for j = 1:numel(eEdges)-1
            if panels{p,2}(i,j) >= 5
                text(ax, i, j, sprintf("%d", panels{p,2}(i,j)), "HorizontalAlignment", "center", ...
                    "FontSize", 9, "Color", "w");
            end
            if p == 2 && outside(i,j)
                plot(ax, i, j, "rx", "MarkerSize", 14, "LineWidth", 2);
            end
        end
    end
    xticks(ax, 1:numel(dEdges)-1); yticks(ax, 1:numel(eEdges)-1);
    xticklabels(ax, compose("%.1f-%.1f", dEdges(1:end-1).', dEdges(2:end).'));
    yticklabels(ax, compose("%.2f-%.2f", eEdges(1:end-1).', min(eEdges(2:end), pi).'));
    xlabel(ax, "Distance to goal [m]", "FontSize", label_fntsz);
    ylabel(ax, "|Heading error| [rad]", "FontSize", label_fntsz);
    title(ax, panels{p,3}, "FontSize", title_fntsz);
    set(ax, "FontSize", ticks_fntsz); xtickangle(ax, 30);
end
cb = colorbar; cb.Layout.Tile = "east"; cb.Label.String = "Command RMSE [m/s]"; cb.FontSize = ticks_fntsz;
exportgraphics(f, fullfile(out_folder, "Fig_WP06_ResidualMap.png"), "Resolution", 300);
exportgraphics(f, fullfile(out_folder, "Fig_WP06_ResidualMap.pdf"), "ContentType", "vector");
savefig(f, fullfile(out_folder, "Fig_WP06_ResidualMap.fig"));
fprintf("\nDone. Outputs in %s\n", out_folder);

%% ===================== FUNCTIONS =====================
function y = norm01(x)
    y = (x - min(x, [], "all", "omitnan")) ./ max(eps, max(x, [], "all", "omitnan") - min(x, [], "all", "omitnan"));
end

function [rho, tau] = residualACF(E, src, maxLag)
% pooled autocorrelation of the residuals of both outputs, computed per run
    num = zeros(1, maxLag); den = 0;
    for s = unique(src).'
        m = src == s;
        for o = 1:size(E, 1)
            e = E(o, m); e = e - mean(e);
            den = den + sum(e.^2);
            for L = 1:maxLag
                num(L) = num(L) + sum(e(1:end-L).*e(1+L:end));
            end
        end
    end
    rho = num/den;
    cut = find(rho < 0.05, 1); if isempty(cut), cut = maxLag + 1; end
    tau = 1 + 2*sum(rho(1:cut-1));
end

function [RM, Nb] = binRMSE(d, e, E, dEdges, eEdges)
    nd = numel(dEdges)-1; ne = numel(eEdges)-1;
    RM = nan(nd, ne); Nb = zeros(nd, ne);
    id = discretize(min(d, dEdges(end)-1e-9), dEdges); ie = discretize(e, eEdges);
    for i = 1:nd
        for j = 1:ne
            m = id == i & ie == j;
            Nb(i,j) = sum(m);
            if Nb(i,j) > 0, RM(i,j) = sqrt(mean(E(m,:).^2, "all")); end
        end
    end
end

function nov = loadNovNested(cache, lag)
    f = dir(fullfile(cache, "sc*_auto_nav_ctrl4_*.mat"));
    nov = struct("X", {}, "U", {});
    for i = 1:numel(f)
        L = load(fullfile(f(i).folder, f(i).name), "R"); R = L.R;
        n  = numel(R.t);
        dx = R.x_set - R.odom_x; dy = R.y_set - R.odom_y;
        Xf = [hypot(dx, dy), angle(exp(1i*(atan2(dy, dx) - R.odom_theta))), ...
              R.left_motor_vel_f, R.right_motor_vel_f];
        X  = [repmat(Xf(1,:), lag, 1); Xf(1:n-lag, :)];
        U  = [R.left_ctrl_vel_set, R.right_ctrl_vel_set];
        keep = R.goal_reached == 0 & R.do_auto_nav ~= 0 & any(U ~= 0, 2);
        keep(1:lag) = false;
        nov(end+1).X = X(keep, :); nov(end).U = U(keep, :); %#ok<AGROW>
    end
end
