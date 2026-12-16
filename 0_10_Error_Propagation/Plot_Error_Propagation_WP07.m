%% WP07: segment check and figure only (no new simulation)
% Author: Hobbani
% Re-does Sections 5 and 6 of Run_Error_Propagation_WP07.m from the saved results.
% Fixes the segment alignment: the segmenter splits a leg from the CURRENT position, so
% a 40 m leg can give 2 sub-goals in one run and 3 in the other (Scenario 3). Segments are
% now paired by their active goal (within 0.5 m) instead of by their index, and segments
% without a partner are left out.
%
% Uses the workspace of the full run if it is still open (R, P, KI, KX). Otherwise it
% loads WP07_out/WP07_results.mat and draws panel (b) from WP07_out/WP07_kernel.csv.
% Run from this folder:  Plot_Error_Propagation_WP07

here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
out_folder = fullfile(here, 'WP07_out');
if ~exist('R', 'var') || ~exist('P', 'var')
    load(fullfile(out_folder, 'WP07_results.mat'), 'R', 'P');
end
haveKI = exist('KI', 'var') && exist('KX', 'var');
KT = readtable(fullfile(out_folder, 'WP07_kernel.csv'));
if haveKI
    g_hat = max(prctile(KI, 90, 1), [], 'omitnan');
    c_hat = max(prctile(KX, 90, 1), [], 'omitnan');
else
    g_hat = max(KT.imp_p90);  c_hat = max(KT.ic_p90);
end

% Plot font sizes (as in Fig. 13)
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
cols = [0 0.4470 0.7410; 0.8500 0.3250 0.0980; 0.9290 0.6940 0.1250];

%% Segment-wise check, segments paired by their goal
SG = table();
for s = 1:3
    S_ = R(s).S; T_ = R(s).T;
    for q = 1:max(S_.seg)
        iS = find(S_.seg == q & S_.active);
        if numel(iS) < 3, continue; end
        gS = S_.g(iS(2),:);                       % goal after the switch step
        qT = unique(T_.seg(T_.active & vecnorm(T_.g - gS, 2, 2) < 0.5));
        qT = qT(qT > 0);
        if isempty(qT), continue; end
        iT = find(T_.seg == qT(1) & T_.active);
        if numel(iT) < 3 || norm(T_.g(iT(2),:) - gS) > 0.5, continue; end
        % both runs must start the segment at (nearly) the same point; a leg split into
        % 3 sub-goals in one run and 2 in the other shares only the final goal
        if norm(S_.x(iS(1),9:10) - T_.x(iT(1),9:10)) > 1, continue; end
        n  = min(numel(iS), numel(iT)); iS = iS(1:n); iT = iT(1:n);
        e0 = norm(S_.x(iS(1),9:11) - T_.x(iT(1),9:11));
        dp = hypot(S_.x(iS,9) - T_.x(iT,9), S_.x(iS,10) - T_.x(iT,10));
        ep = S_.u(iS,:) - S_.uT(iS,:); ep(~isfinite(ep)) = 0;
        E  = sum(vecnorm(ep, 2, 2));
        dpath = mean(min(hypot(S_.x(iS,9) - T_.x(iT,9).', S_.x(iS,10) - T_.x(iT,10).'), [], 2));
        len = norm(gS - S_.x(iS(1),9:10));
        SG = [SG; table(s, q, qT(1), len, n, e0, E, E/n, max(dp), dpath, c_hat*e0 + g_hat*E, ...
            'VariableNames', ["scenario","segment","segment_teacher","length","steps","e0", ...
            "sum_eps","mean_eps","max_dev","path_dev","budget"])]; %#ok<AGROW>
    end
end
SG.inside = SG.max_dev <= SG.budget;
SG.gain   = SG.max_dev ./ SG.sum_eps;
writetable(SG, fullfile(out_folder, 'WP07_segments.csv'));
disp(SG);
fprintf('Paired segments: %d; inside the budget: %d; largest max_dev/budget: %.3f\n', ...
    height(SG), sum(SG.inside), max(SG.max_dev ./ SG.budget));
fprintf('Gain max_dev/sum_eps: min %.4f, median %.4f, max %.4f m per m/s\n', ...
    min(SG.gain), median(SG.gain), max(SG.gain));
fprintf('Spearman rho(sum_eps, max_dev) = %.3f, (sum_eps, path_dev) = %.3f\n', ...
    corr(SG.sum_eps, SG.max_dev, 'type', 'Spearman'), corr(SG.sum_eps, SG.path_dev, 'type', 'Spearman'));

%% Figure
f = figure(70); clf; set(f, 'Position', [50 50 2500 650], 'Color', 'w');

% (a) on-policy error against the time since the segment start
subplot(1,3,1); hold on; grid minor;
h = gobjects(1,3); tAll = []; eAll = [];
for s = 1:3
    S_ = R(s).S; m = S_.active & all(isfinite(S_.uT), 2);
    t = S_.tseg(m)*P.dT; e = vecnorm(S_.u(m,:) - S_.uT(m,:), 2, 2);
    h(s) = plot(t, e, '.', 'Color', cols(s,:), 'MarkerSize', 16);
    tAll = [tAll; t]; eAll = [eAll; e]; %#ok<AGROW>
end
edges = 0:1:45; tc = edges(1:end-1) + 0.5; med = nan(size(tc));
for b = 1:numel(tc)
    k = tAll >= edges(b) & tAll < edges(b+1);
    if nnz(k) >= 20, med(b) = median(eAll(k)); end
end
hm = plot(tc, med, 'k-', 'LineWidth', 2.5);
xlim([0 45]);
xlabel('Time since segment start [s]', 'FontSize', label_fntsz);
ylabel('|\epsilon_k| [m/s]', 'FontSize', label_fntsz);
title('(a) On-policy approximation error', 'FontSize', title_fntsz, 'FontWeight', 'bold');
set(gca, 'FontSize', ticks_fntsz);
legend([h hm], {'Scenario 1','Scenario 2','Scenario 3','Median (1 s bins)'}, ...
    'FontSize', legend_fntsz, 'Location', 'northeast');

% (b) teacher loop after a one-step command error
subplot(1,3,2); hold on; grid minor;
if haveKI
    mm = (0:size(KI,2)-1)*P.dT;
    plot(mm, median(KI, 1, 'omitnan'), 'k-', 'LineWidth', 2.2);
    plot(mm, prctile(KI, 90, 1), 'k--', 'LineWidth', 2.2);
else
    plot(KT.m*P.dT, KT.imp_median, 'k-o', 'LineWidth', 2.2, 'MarkerFaceColor', 'k');
    plot(KT.m*P.dT, KT.imp_p90, 'k--s', 'LineWidth', 2.2);
end
xlabel('Time after the command error [s]', 'FontSize', label_fntsz);
ylabel('|\Deltap| / |\delta| [m per m/s]', 'FontSize', label_fntsz);
title('(b) Teacher loop, one-step command error', 'FontSize', title_fntsz, 'FontWeight', 'bold');
set(gca, 'FontSize', ticks_fntsz);
legend({'Median','90th percentile'}, 'FontSize', legend_fntsz, 'Location', 'northwest');

% (c) largest deviation from the teacher against the accumulated on-policy error
subplot(1,3,3); hold on; grid minor;
hs = gobjects(1,3);
for s = 1:3
    r = SG.scenario == s;
    hs(s) = plot(SG.sum_eps(r), SG.max_dev(r), 'o', 'Color', cols(s,:), ...
        'MarkerFaceColor', cols(s,:), 'MarkerSize', 9);
end
gmed = median(SG.gain);
xx = linspace(0, max(SG.sum_eps)*1.05, 50);
hl = plot(xx, gmed*xx, 'k--', 'LineWidth', 1.8);
xlabel('\Sigma_j |\epsilon_j| over the segment [m/s]', 'FontSize', label_fntsz);
ylabel('Largest deviation from teacher [m]', 'FontSize', label_fntsz);
title('(c) Deviation vs accumulated error', 'FontSize', title_fntsz, 'FontWeight', 'bold');
set(gca, 'FontSize', ticks_fntsz);
legend([hs hl], {'Scenario 1','Scenario 2','Scenario 3', ...
    sprintf('Median ratio %.3f m per m/s', gmed)}, 'FontSize', legend_fntsz, 'Location', 'northwest');

savefig(f, fullfile(out_folder, 'Fig_WP07_ErrorPropagation.fig'));
exportgraphics(f, fullfile(out_folder, 'Fig_WP07_ErrorPropagation.png'), 'Resolution', 600);
exportgraphics(f, fullfile(out_folder, 'Fig_WP07_ErrorPropagation.pdf'), 'ContentType', 'vector');
fprintf('\nDone. Outputs in %s\n', out_folder);
