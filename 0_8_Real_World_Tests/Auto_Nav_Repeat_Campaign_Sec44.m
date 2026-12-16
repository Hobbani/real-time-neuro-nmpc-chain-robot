function Auto_Nav_Repeat_Campaign_Sec44(campaign_folder)
% Author: Hobbani
% Sec. 4.4: repeatability and controller timing.
% Pass "2026-11-29" for 4 scenarios x 3 controllers x 5 repeats (network only).
% The default "2026-12-05" includes the supervisor.
% 5 scenarios x 3 controllers x 6 repeats = 90 outdoor runs on Horizon XIX
% (two sessions of 3 repeats, battery charged in between).
% The firmware of 3 Dec runs the waypoint segmentation and the sliding-mode
% fallback for Neuro-NMPC; Scenario 5 has four legs longer than d_max = 20 m.
%
% Output (in out_folder):
%   Fig_Sec44_Repeatability_Runtime.{fig,png,pdf}  1x2 figure
%     (a) closed-loop controller evaluation time per scenario (log axis)
%     (b) cross-track RMS error of every run per scenario
%   Table_Sec44.tex     one table: R^2, RMSE, cross-track error, completion time
%                       (mean +/- SD over runs) and runtime (mean, P99 over samples)
%   Sec44_per_run.csv   one row per run (all metrics, for checking)
%   Sec44_summary.csv   the numbers behind Table_Sec44.tex
%   Sec44_runtime_pooled.csv  runtime per controller over all runs (Table 12)
%   Sec44_runtime_parts.csv   Neuro-NMPC: network, segmenter and fallback times
%   Sec44_fallback.csv        Neuro-NMPC: executed fallback share and episodes per run
%
% WP01/WP04 supplement (30 Nov 2026): runtime P95 per scenario and pooled,
% mean cross-track error, and the positioning error at the waypoints:
%   closest approach: smallest distance to waypoint k while k is active
%                     (plus 2 s after the switch)
%   stop error:       mean distance to waypoint k while the robot dwells there
%                     (goal_reached = true), i.e. where the robot actually stands
%
% Built on Auto_Nav_Mode_Analysis_Neuro_All_Scenarios.m: same bag reader, same
% 0.1 s grid and the same R^2/RMSE (calculateControllerMetrics +
% calculateOverallMetrics), so the values compare directly with Table 10.
%
% Runtime: /ctrl_runtime [s] while goal_reached is false and do_auto_nav is
% true. For Neuro-NMPC the closed-loop time of one step is the sum of
% /ctrl_runtime (network), /segmenter_runtime and /fallback_runtime of that step
% (nearest message in time); Terminal/Nested: /ctrl_runtime (solver). While goal_reached is true the robot dwells at the waypoint and
% ctrl_runtime is 0. The few zeros left after the gate sit on the one-cycle
% offset at the waypoint switches and are dropped (and counted).
%
% Cross-track error (CTE): distance of (odom_x, odom_y) to the straight segment
% from the previous to the active waypoint, over samples with goal_reached false.
% Completion time: from the start of the autonomous mode until the robot enters
% the tolerance circle of the final waypoint. Each run is one observation for
% the tracking metrics (mean +/- SD over runs).
%
% R2022b+ with ROS Toolbox (ros2bagreader). No Statistics Toolbox.

arguments
    campaign_folder (1,1) string {mustBeMember(campaign_folder, ["2026-11-29","2026-12-05"])} = "2026-12-05"
end
supervised = campaign_folder == "2026-12-05";
scenarios = 0:(3 + supervised);
repeats = 5 + supervised;


%% ---------- CONFIG ----------
out_folder      = "Sec44_" + campaign_folder;
use_cache       = true;                  % re-use synchronised bags from out_folder/cache
export_figs     = true;                  % .fig + .png (300 dpi) + .pdf

keep_modes  = [3 4 5];                   % 3: Terminal, 4: Nested, 5: Neuro
dT          = 0.1;                       % synchronisation grid [s]
Ts          = 0.1;                       % controller sampling time = deadline [s]
wp_tol      = 0.3;                       % waypoint acceptance radius [m]
drop_boundary_zeros = true;              % drop ctrl_runtime == 0 left after the goal_reached gate
max_samples_safety  = 5e6;

controller_order = ["Terminal-NMPC","Nested-NMPC","Neuro-NMPC"];
ctrl_short       = ["Terminal","Nested","Neuro"];
Colors = [0.00 0.60 0.00;                % Terminal: green  (as in Fig. 15)
          0.00 0.00 1.00;                % Nested:   blue
          0.00 0.00 0.00];               % Neuro:    black

title_fntsz = 18; legend_fntsz = 17; label_fntsz = 16; ticks_fntsz = 16;
mk = 1.0;                                % global scale for all marker sizes

topicSpecs = [ ...
    struct("key","ctrl_mode",          "name","/ctrl_mode",            "type","float"); ...
    struct("key","do_auto_nav",        "name","/do_auto_nav",          "type","bool" ); ...
    struct("key","driven_dist",        "name","/driven_dist",          "type","float"); ...
    struct("key","left_ctrl_vel_set",  "name","/left_ctrl_vel_set",    "type","float"); ...
    struct("key","left_motor_vel",     "name","/left_motor_vel",       "type","float"); ...
    struct("key","odom_theta",         "name","/odom_theta",           "type","float"); ...
    struct("key","odom_x",             "name","/odom_x",               "type","float"); ...
    struct("key","odom_y",             "name","/odom_y",               "type","float"); ...
    struct("key","right_ctrl_vel_set", "name","/right_ctrl_vel_set",   "type","float"); ...
    struct("key","right_motor_vel",    "name","/right_motor_vel",      "type","float"); ...
    struct("key","x_set",              "name","/x_set",                "type","float"); ...
    struct("key","y_set",              "name","/y_set",                "type","float"); ...
    struct("key","ctrl_runtime",       "name","/ctrl_runtime",         "type","float"); ...
    struct("key","segmenter_runtime",  "name","/segmenter_runtime",    "type","float"); ...
    struct("key","fallback_runtime",   "name","/fallback_runtime",     "type","float"); ...
    struct("key","smc_fallback_active","name","/smc_fallback_active",  "type","bool" ); ...
    struct("key","ctrl_optim_iter",    "name","/ctrl_optim_iter",      "type","float"); ...
    struct("key","goal_reached",       "name","/goal_reached",         "type","bool" ) ...
];
% raw (unsynchronised) copies kept for the runtime gate and the step-wise setpoints
raw_keys = ["ctrl_runtime","segmenter_runtime","fallback_runtime","smc_fallback_active","goal_reached","do_auto_nav","x_set","y_set","ctrl_optim_iter"];

%% ---------- Waypoints (same lists as the firmware and the old script) ----------
waypoints_all = cell(1,5);
waypoints_all{1} = [0 0; 8 1; 7 4; -3 5; -6 1; -4 -4; 0 0];
waypoints_all{2} = [0 0; 7 3; 0 3; 7 0; 0 0; 0 0; 0 0];
waypoints_all{3} = [0 0; 4 2; 8 -1; 12 3; 16 0; 12 -4; 6 -2; 0 0];
waypoints_all{4} = [0 0; 10 6; 22 8; 28 -2; 18 -10; 4 -12; -8 -4; 0 0];
waypoints_all{5} = [0 0; 27 2; 22 7; 0 -6; -6 0; 4 7; 25 7; 0 0];   % added 3 Dec: legs up to 27 m

if ~exist(out_folder, "dir"), mkdir(out_folder); end
cache_folder = fullfile(out_folder, "cache");
if ~exist(cache_folder, "dir"), mkdir(cache_folder); end

%% ===================== LOAD AND SYNCHRONISE ALL BAGS =====================
runs = struct([]);
for s = 1:numel(scenarios)
    scenario = scenarios(s);
    folder   = fullfile(campaign_folder, "sc" + scenario);
    bagDirs  = dir(fullfile(folder, "sc" + scenario + "_auto_nav_ctrl*"));
    bagDirs  = bagDirs([bagDirs.isdir]);

    for i = 1:numel(bagDirs)
        tok = regexp(bagDirs(i).name, '^sc\d+_auto_nav_ctrl(\d+)_\w+?_(\d{8}_\d{6})$', 'tokens', 'once');
        if isempty(tok), continue; end
        mode = str2double(tok{1});
        if ~ismember(mode, keep_modes), continue; end

        bagFolder = fullfile(bagDirs(i).folder, bagDirs(i).name);
        cache_mat = fullfile(cache_folder, bagDirs(i).name + ".mat");
        if use_cache && isfile(cache_mat)
            L = load(cache_mat, "R"); R = L.R;
        else
            R = loadAndSyncBag(bagFolder, topicSpecs, raw_keys, dT, max_samples_safety);
            if isempty(R), continue; end
            save(cache_mat, "R");
        end

        R.scenario  = scenario;
        R.mode      = mode;
        R.ctrl_idx  = find(keep_modes == mode);
        R.ctrl_name = controller_order(R.ctrl_idx);
        R.stamp     = string(tok{2});
        R.repeat    = NaN;
        runs = [runs; R]; %#ok<AGROW>
        fprintf("  %-50s  %6d samples\n", bagDirs(i).name, numel(R.t));
    end
end
if isempty(runs), error("No bags found in %s.", campaign_folder); end

% Number repeats chronologically across recording sessions.
for s = scenarios
    for m = keep_modes
        k = find([runs.scenario] == s & [runs.mode] == m);
        assert(numel(k) == repeats, "Unexpected run count for sc%d ctrl%d", s, m);
        [~, o] = sort([runs(k).stamp]);
        for j = 1:numel(o), runs(k(o(j))).repeat = j; end
    end
end

%% ===================== PER-RUN METRICS =====================
nR = numel(runs);
rows = cell(nR, 1);
rt_samples = cell(nR, 1);                % accepted runtime samples [ms]
wp_dmin    = cell(nR, 1);                % closest approach per waypoint [m]
wp_stop    = cell(nR, 1);                % stop error per dwell [m]
rt_parts   = cell(nR, 1);                % Neuro: [network segmenter fallback] [ms]
fb_flag    = cell(nR, 1);                % executed fallback flag on the accepted steps
for i = 1:nR
    R = runs(i);
    W = uniqueConsecutive(waypoints_all{R.scenario + 1});

    % ---- legacy metrics: identical to Auto_Nav_Mode_Analysis_Neuro_All_Scenarios.m ----
    mask = R.do_auto_nav(:) == 1;
    tvec = (0:dT:(sum(mask)*dT - dT)).';
    mx = calculateControllerMetrics(R.x_set(mask), R.odom_x(mask), tvec);
    my = calculateControllerMetrics(R.y_set(mask), R.odom_y(mask), tvec);
    ma = calculateOverallMetrics(mx, my);

    % ---- path metrics ----
    P  = pathMetrics(R, W, mask, dT, wp_tol);
    wp_dmin{i} = P.dmin; wp_stop{i} = P.stop;

    % ---- runtime ----
    [rt, n_gate, n_zero, n_bnd, parts, fb] = runtimeSamples(R, drop_boundary_zeros, supervised && R.mode == 5);
    rt_parts{i} = 1e3*parts; fb_flag{i} = fb;
    rt_ms = 1e3 * rt;
    rt_samples{i} = rt_ms;
    st = describe(rt_ms);

    di = R.driven_dist; di = di(isfinite(di));
    rows{i} = { i, R.scenario + 1, ctrl_short(R.ctrl_idx), R.repeat, R.bag_name, ...
        sum(mask)*dT, di(end), P.t_complete, P.n_reached, P.n_wp, 100*P.n_reached/P.n_wp, P.d_wp_max, ...
        ma.R_squared, ma.RMSE, ma.ISE, ma.IAE, ma.ITAE, ma.ITSE, ...
        mean(P.dmin, "omitnan"), mean(P.stop), max([P.stop; NaN]), numel(P.stop), ...
        P.cte_rms, P.cte_mean, P.cte_p95, P.cte_max, P.cte_rms_all, ...
        n_gate, n_zero, n_bnd, st.n, st.mean, st.sd, pctl(rt_ms, 5), st.median, st.p95, st.p99, st.max, ...
        sum(rt_ms > 1e3*Ts), mean(R.ctrl_optim_iter(mask & R.goal_reached(:) == 0), "omitnan") };
end
runTbl = cell2table(vertcat(rows{:}), "VariableNames", { ...
    'RunIdx','Scenario','Controller','Repeat','Bag', ...
    'Duration_s','DrivenDist_m','CompletionTime_s','WP_reached','WP_total','WP_completion_pct','WP_maxMinDist_m', ...
    'R2_pct','RMSE_m','ISE','IAE','ITAE','ITSE', ...
    'WP_closest_mean_m','WP_stop_mean_m','WP_stop_max_m','WP_stop_n', ...
    'CTE_RMS_m','CTE_mean_m','CTE_P95_m','CTE_max_m','CTE_RMS_allSamples_m', ...
    'RT_gate_n','RT_zero_dropped','RT_nonzero_while_goal','RT_n','RT_mean_ms','RT_sd_ms','RT_P05_ms','RT_median_ms','RT_P95_ms','RT_P99_ms','RT_max_ms', ...
    'RT_deadline_miss','SQP_iter_mean'});
runTbl.Bag        = string(runTbl.Bag);
runTbl.Controller = categorical(string(runTbl.Controller), ctrl_short, "Ordinal", true);
runTbl = sortrows(runTbl, {'Scenario','Controller','Repeat'});
writetable(runTbl, fullfile(out_folder, "Sec44_per_run.csv"));

% sanity: the design is complete?
cnt = groupcounts(runTbl, {'Scenario','Controller'});
fprintf("\nRuns per scenario and controller:\n"); disp(cnt);
if any(runTbl.WP_reached < runTbl.WP_total)
    warning("Some runs missed a waypoint; see Sec44_per_run.csv (WP_reached).");
end

%% ===================== SUMMARY: one row per scenario and controller =====================
S = table();
for s = scenarios + 1
    for c = 1:numel(ctrl_short)
        k = find(runTbl.Scenario == s & runTbl.Controller == ctrl_short(c));
        if isempty(k), continue; end
        x  = vertcat(rt_samples{runTbl.RunIdx(k)});          % pooled runtime samples [ms]
        st = describe(x);
        dm = vertcat(wp_dmin{runTbl.RunIdx(k)});
        sp = vertcat(wp_stop{runTbl.RunIdx(k)});
        S = [S; table(s, ctrl_short(c), numel(k), ...
            mean(runTbl.R2_pct(k)),           std(runTbl.R2_pct(k)), ...
            mean(runTbl.RMSE_m(k)),           std(runTbl.RMSE_m(k)), ...
            mean(runTbl.CTE_RMS_m(k)),        std(runTbl.CTE_RMS_m(k)), ...
            mean(runTbl.CTE_max_m(k)),        std(runTbl.CTE_max_m(k)), ...
            mean(runTbl.CTE_mean_m(k)),       std(runTbl.CTE_mean_m(k)), ...
            mean(dm, "omitnan"), max(dm), mean(sp), max(sp), numel(sp), ...
            mean(runTbl.CompletionTime_s(k)), std(runTbl.CompletionTime_s(k)), ...
            mean(runTbl.DrivenDist_m(k)),     std(runTbl.DrivenDist_m(k)), ...
            sum(runTbl.WP_reached(k)), sum(runTbl.WP_total(k)), ...
            st.n, st.mean, st.sd, st.median, st.p95, st.p99, st.max, sum(x > 1e3*Ts), std(runTbl.RT_mean_ms(k)), ...
            'VariableNames', {'Scenario','Controller','n_runs', ...
            'R2_mean','R2_sd','RMSE_mean','RMSE_sd','CTE_RMS_mean','CTE_RMS_sd','CTE_max_mean','CTE_max_sd', ...
            'CTE_mean_mean','CTE_mean_sd','WP_closest_mean','WP_closest_max','WP_stop_mean','WP_stop_max','WP_stop_n', ...
            'Time_mean','Time_sd','Dist_mean','Dist_sd','WP_reached','WP_total', ...
            'RT_n','RT_mean_ms','RT_sd_ms','RT_median_ms','RT_P95_ms','RT_P99_ms','RT_max_ms','RT_deadline_miss','RT_runmean_sd_ms'})]; %#ok<AGROW>
    end
end
writetable(S, fullfile(out_folder, "Sec44_summary.csv"));
disp(S(:, {'Scenario','Controller','n_runs','R2_mean','R2_sd','RMSE_mean','RMSE_sd','CTE_RMS_mean','CTE_RMS_sd','Time_mean','RT_mean_ms','RT_P99_ms'}));

% numbers for the text: all scenarios pooled
fprintf("\nRuntime, all scenarios pooled (goal_reached = false):\n");
pooled = struct(); Pt = table();
for c = 1:numel(ctrl_short)
    k  = runTbl.Controller == ctrl_short(c);
    x  = vertcat(rt_samples{runTbl.RunIdx(k)});
    st = describe(x);
    pooled.(ctrl_short(c)) = st;
    fprintf("  %-9s N = %6d  mean %.4f ms  SD %.4f  median %.4f  P95 %.4f  P99 %.4f  max %.4f\n", ...
        ctrl_short(c), st.n, st.mean, st.sd, st.median, st.p95, st.p99, st.max);
    Pt = [Pt; table(ctrl_short(c), sum(k), st.n, st.mean, st.sd, st.median, st.p95, st.p99, st.max, ...
        100*st.mean/(1e3*Ts), 100*st.p99/(1e3*Ts), sum(x > 1e3*Ts), ...
        'VariableNames', {'Controller','n_runs','RT_n','RT_mean_ms','RT_sd_ms','RT_median_ms','RT_P95_ms','RT_P99_ms','RT_max_ms', ...
        'Budget_mean_pct','Budget_P99_pct','RT_deadline_miss'})]; %#ok<AGROW>
end
writetable(Pt, fullfile(out_folder, "Sec44_runtime_pooled.csv"));

if supervised
    % Neuro-NMPC: the three parts of the closed-loop time, pooled
    kN = runTbl.RunIdx(runTbl.Controller == "Neuro");
    X  = vertcat(rt_parts{kN});
    part_names = ["Network","Segmenter","Fallback","Total"];
    Xp = [X sum(X, 2)];
    PP = table();
    for j = 1:4
        st = describe(Xp(:, j));
        PP = [PP; table(part_names(j), st.n, st.mean, st.sd, st.median, st.p95, st.p99, st.max, ...
            'VariableNames', {'Part','n','mean_ms','sd_ms','median_ms','P95_ms','P99_ms','max_ms'})]; %#ok<AGROW>
    end
    writetable(PP, fullfile(out_folder, "Sec44_runtime_parts.csv"));
    fprintf("\nNeuro-NMPC closed-loop time, parts [us]:\n");
    for j = 1:4
        fprintf("  %-9s mean %6.2f  median %6.2f  P95 %6.2f  P99 %6.2f  max %8.1f\n", PP.Part(j), ...
            1e3*PP.mean_ms(j), 1e3*PP.median_ms(j), 1e3*PP.P95_ms(j), 1e3*PP.P99_ms(j), 1e3*PP.max_ms(j));
    end

    % Neuro-NMPC: executed fallback (share of the accepted control steps, episodes)
    FB = table();
    for k = kN.'
        f  = fb_flag{k}(:);
        d  = diff([0; f; 0]); L = (find(d == -1) - find(d == 1))*dT;
        FB = [FB; table(runTbl.Scenario(runTbl.RunIdx == k), runTbl.Repeat(runTbl.RunIdx == k), ...
            100*mean(f), numel(L), median([L; NaN], "omitnan"), max([L; 0]), ...
            'VariableNames', {'Scenario','Repeat','FB_share_pct','FB_episodes','FB_median_s','FB_longest_s'})]; %#ok<AGROW>
    end
    writetable(FB, fullfile(out_folder, "Sec44_fallback.csv"));
    fprintf("\nNeuro-NMPC executed fallback per scenario (mean +/- SD over runs):\n");
    for s = scenarios + 1
        k = FB.Scenario == s;
        fprintf("  Sc %d  share %.1f +/- %.1f %%  episodes %.1f per run  longest %.1f s\n", s, ...
            mean(FB.FB_share_pct(k)), std(FB.FB_share_pct(k)), mean(FB.FB_episodes(k)), max(FB.FB_longest_s(k)));
    end
end
fprintf("  Nested / Neuro: %.0fx (mean), %.0fx (median), %.0fx (P99)\n", ...
    pooled.Nested.mean/pooled.Neuro.mean, pooled.Nested.median/pooled.Neuro.median, pooled.Nested.p99/pooled.Neuro.p99);
fprintf("  deadline misses at Ts = %g ms: %d\n", 1e3*Ts, sum(runTbl.RT_deadline_miss));
fprintf("  waypoints reached: %d of %d\n", sum(runTbl.WP_reached), sum(runTbl.WP_total));
fprintf("  boundary zeros dropped: %d\n", sum(runTbl.RT_zero_dropped));

fprintf("\nRuntime per scenario (P95 and P99 over the samples of all repeats) [ms]:\n");
for i = 1:height(S)
    fprintf("  Sc %d %-9s mean %8.4f  median %8.4f  P95 %8.4f  P99 %8.4f  max %8.4f\n", S.Scenario(i), S.Controller(i), ...
        S.RT_mean_ms(i), S.RT_median_ms(i), S.RT_P95_ms(i), S.RT_P99_ms(i), S.RT_max_ms(i));
end

fprintf("\nCross-track error and positioning error at the waypoints [m]:\n");
for i = 1:height(S)
    fprintf("  Sc %d %-9s CTE mean %.3f +/- %.3f  RMS %.3f  max %.3f | closest approach mean %.3f max %.3f | stop error mean %.3f max %.3f (n = %d)\n", ...
        S.Scenario(i), S.Controller(i), S.CTE_mean_mean(i), S.CTE_mean_sd(i), S.CTE_RMS_mean(i), S.CTE_max_mean(i), ...
        S.WP_closest_mean(i), S.WP_closest_max(i), S.WP_stop_mean(i), S.WP_stop_max(i), S.WP_stop_n(i));
end
for c = 1:numel(ctrl_short)
    k  = runTbl.Controller == ctrl_short(c);
    dm = vertcat(wp_dmin{runTbl.RunIdx(k)}); sp = vertcat(wp_stop{runTbl.RunIdx(k)});
    fprintf("  all  %-9s closest approach mean %.3f max %.3f | stop error mean %.3f max %.3f (n = %d)\n", ...
        ctrl_short(c), mean(dm, "omitnan"), max(dm), mean(sp), max(sp), numel(sp));
end

writeLatexSec44(fullfile(out_folder, "Table_Sec44.tex"), S, Ts);

%% ===================== FIGURE: 1 x 2 =====================
f = figure("Name","Sec. 4.4","Color","w","Units","centimeters","Position",[2 2 34 14]);
tl = tiledlayout(f, 1, 2, "TileSpacing","compact", "Padding","compact");
dx = 0.26;                                  % offset of the three controllers around a scenario

% (a) runtime per scenario, pooled over all repeats
ax = nexttile(tl); hold(ax, "on");
hb = gobjects(1, numel(ctrl_short));
for c = 1:numel(ctrl_short)
    xs = []; ys = [];
    for s = scenarios + 1
        k = runTbl.Scenario == s & runTbl.Controller == ctrl_short(c);
        y = vertcat(rt_samples{runTbl.RunIdx(k)});
        xs = [xs; repmat(s + (c-2)*dx, numel(y), 1)]; %#ok<AGROW>
        ys = [ys; y]; %#ok<AGROW>
        plot(ax, s + (c-2)*dx, pctl(y, 99), "^", "Color",Colors(c,:), "MarkerFaceColor","w", ...
            "LineWidth",1.2, "MarkerSize",9*mk, "HandleVisibility","off");
        plot(ax, s + (c-2)*dx, max(y), "x", "Color",Colors(c,:), "LineWidth",1.5, "MarkerSize",11*mk, "HandleVisibility","off");
    end
    hb(c) = boxchart(ax, xs, ys, "BoxWidth",0.2, "BoxFaceColor",Colors(c,:), "BoxFaceAlpha",0.25, ...
        "WhiskerLineColor",Colors(c,:), "MarkerStyle","none", "LineWidth",1);
end
hT  = yline(ax, 1e3*Ts, "r--", "LineWidth",1.3);
hP  = plot(ax, nan, nan, "k^", "MarkerFaceColor","w", "LineWidth",1.2, "MarkerSize",9*mk);
hM  = plot(ax, nan, nan, "kx", "LineWidth",1.5, "MarkerSize",11*mk);
set(ax, "YScale","log", "XTick",scenarios + 1, "FontSize",ticks_fntsz);
xlim(ax, [0.5, numel(scenarios) + 0.5]); ylim(ax, [3e-3, 3e2]); grid(ax, "on"); set(ax, "YMinorGrid","on", "YMinorTick","on"); box(ax, "on");
xlabel(ax, "Scenario", "FontSize",label_fntsz);
ylabel(ax, "Controller evaluation time [ms]", "FontSize",label_fntsz);
title(ax, "(a) Closed-loop runtime", "FontSize",title_fntsz, "FontWeight","normal");
legend(ax, [hb hT hP hM], [controller_order, sprintf("T_s = %g ms", 1e3*Ts), "P99", "max"], ...
    "Location","northoutside", "Orientation","horizontal", "NumColumns",3, "FontSize",legend_fntsz, "Box","off");

% (b) cross-track RMS error, one marker per run
ax = nexttile(tl); hold(ax, "on");
for c = 1:numel(ctrl_short)
    for s = scenarios + 1
        k = runTbl.Scenario == s & runTbl.Controller == ctrl_short(c);
        y = runTbl.CTE_RMS_m(k);
        x0 = s + (c-2)*dx;
        boxchart(ax, x0*ones(size(y)), y, "BoxWidth",0.2, "BoxFaceColor",Colors(c,:), "BoxFaceAlpha",0.25, ...
            "WhiskerLineColor",Colors(c,:), "MarkerStyle","none", "LineWidth",1, "HandleVisibility","off");
        scatter(ax, x0 + linspace(-0.07, 0.07, numel(y)).', y, 45*mk^2, Colors(c,:), "filled", ...
            "MarkerEdgeColor","w", "LineWidth",0.6, "HandleVisibility","off");
    end
    plot(ax, nan, nan, "o", "Color",Colors(c,:), "MarkerFaceColor",Colors(c,:), "MarkerSize",10*mk, "DisplayName",controller_order(c));
end
set(ax, "XTick",scenarios + 1, "FontSize",ticks_fntsz);
xlim(ax, [0.5, numel(scenarios) + 0.5]); ylim(ax, [0, 1.12*max(runTbl.CTE_RMS_m)]); grid(ax, "on"); set(ax, "YMinorGrid","on", "YMinorTick","on"); box(ax, "on");
xlabel(ax, "Scenario", "FontSize",label_fntsz);
ylabel(ax, "Cross-track RMS error [m]", "FontSize",label_fntsz);
title(ax, sprintf("(b) Tracking accuracy, %d runs each", max(runTbl.Repeat)), "FontSize",title_fntsz, "FontWeight","normal");
legend(ax, "Location","northoutside", "Orientation","horizontal", "FontSize",legend_fntsz, "Box","off");

exportFigure(f, fullfile(out_folder, "Fig_Sec44_Repeatability_Runtime"), export_figs);
fprintf("\nOutputs in %s\n", out_folder);

end

%% ======================== Helpers ========================
function writeLatexSec44(fname, S, Ts)
    fid = fopen(fname, "w"); c = onCleanup(@() fclose(fid));
    fprintf(fid, "%% generated by Auto_Nav_Repeat_Campaign_Sec44.m\n");
    fprintf(fid, "%% tracking metrics: mean $\\pm$ SD over n runs; runtime: all samples with goal_reached = false of the n runs\n");
    fprintf(fid, "\\begin{tabular}{llcccccrr}\n\\hline\n");
    fprintf(fid, "Scen. & Controller & $R^2$ & RMSE & CTE$_\\mathrm{RMS}$ & CTE$_\\mathrm{max}$ & Time & $\\bar{t}_\\mathrm{c}$ & $t_{\\mathrm{c},99}$ \\\\\n");
    fprintf(fid, " & & [\\%%] & [m] & [m] & [m] & [s] & [ms] & [ms] \\\\\n\\hline\n");
    for i = 1:height(S)
        if i > 1 && S.Scenario(i) ~= S.Scenario(i-1), fprintf(fid, "\\hline\n"); end
        sc = ""; if i == 1 || S.Scenario(i) ~= S.Scenario(i-1), sc = string(S.Scenario(i)); end
        fprintf(fid, "%s & %s & $%.2f \\pm %.2f$ & $%.3f \\pm %.3f$ & $%.3f \\pm %.3f$ & $%.3f \\pm %.3f$ & $%.1f \\pm %.1f$ & %s & %s \\\\\n", ...
            sc, S.Controller(i), S.R2_mean(i), S.R2_sd(i), S.RMSE_mean(i), S.RMSE_sd(i), ...
            S.CTE_RMS_mean(i), S.CTE_RMS_sd(i), S.CTE_max_mean(i), S.CTE_max_sd(i), ...
            S.Time_mean(i), S.Time_sd(i), num(S.RT_mean_ms(i)), num(S.RT_P99_ms(i)));
    end
    fprintf(fid, "\\hline\n\\end{tabular}\n");
    fprintf(fid, "%% waypoints reached: %d of %d; deadline misses at Ts = %g ms: %d\n", ...
        sum(S.WP_reached), sum(S.WP_total), 1e3*Ts, sum(S.RT_deadline_miss));
    function s = num(x)
        if x >= 10, s = sprintf("%.1f", x); elseif x >= 0.1, s = sprintf("%.2f", x); else, s = sprintf("%.4f", x); end
    end
end

function R = loadAndSyncBag(bagFolder, topicSpecs, raw_keys, dT, max_samples_safety)
% Same synchronisation as Auto_Nav_Mode_Analysis_Neuro_All_Scenarios.m, plus raw copies.
    R = [];
    try
        bag = ros2bagreader(bagFolder);
    catch
        db3 = dir(fullfile(bagFolder, "*.db3"));
        if isempty(db3), warning("Skipping %s (no db3).", bagFolder); return; end
        bag = ros2bagreader(fullfile(db3(1).folder, db3(1).name));
    end
    T_abs = struct(); Y = struct(); present = false(1, numel(topicSpecs));
    for k = 1:numel(topicSpecs)
        spec = topicSpecs(k);
        [tsec, y] = readTopicAsSecondsRobust(bag, spec.name, spec.type);
        if ~isempty(tsec)
            [tsec, o] = sort(tsec(:)); y = y(o);
            [tsec, iu] = unique(tsec, "stable"); y = y(iu);
            present(k) = true;
        end
        T_abs.(spec.key) = tsec; Y.(spec.key) = y;
    end
    if ~any(present), warning("No topics in %s.", bagFolder); return; end

    firsts = arrayfun(@(k) T_abs.(topicSpecs(k).key)(1),   find(present));
    lasts  = arrayfun(@(k) T_abs.(topicSpecs(k).key)(end), find(present));
    t0 = max(firsts); t1 = min(lasts);
    if t1 <= t0, warning("No common overlap in %s.", bagFolder); return; end
    t_abs = (t0:dT:t1).';
    if numel(t_abs) > max_samples_safety
        t_abs = linspace(t0, t1, max_samples_safety).';
    end

    [~, nm] = fileparts(bagFolder);
    R.folder = string(bagFolder); R.bag_name = string(nm);
    R.t = t_abs - t_abs(1); R.t_abs = t_abs;
    for k = 1:numel(topicSpecs)
        key = topicSpecs(k).key; t = T_abs.(key); y = Y.(key);
        if isempty(t), R.(key) = nan(numel(t_abs),1); continue; end
        if topicSpecs(k).type == "bool"
            R.(key) = double(zoh(t, double(y), t_abs) ~= 0);
        elseif numel(t) == 1
            R.(key) = repmat(y, numel(t_abs), 1);
        else
            R.(key) = interp1(t, y, t_abs, "linear", "extrap");
        end
    end
    % step-wise setpoints (the legacy metric keeps the interpolated ones above)
    R.x_set_step = zoh(T_abs.x_set, Y.x_set, t_abs);
    R.y_set_step = zoh(T_abs.y_set, Y.y_set, t_abs);
    for k = raw_keys
        R.raw.(k).t = T_abs.(k); R.raw.(k).y = Y.(k);
    end
end

function yq = zoh(t, y, tq)
% zero-order hold: last sample at or before tq (first sample before the start)
    if isempty(t), yq = nan(size(tq)); return; end
    if numel(t) == 1, yq = repmat(y(1), size(tq)); return; end
    idx = interp1(t, (1:numel(t)).', tq, "previous");
    idx(tq < t(1))   = 1;
    idx(tq >= t(end)) = numel(t);
    yq = y(idx);
    yq = yq(:);
end

function W = uniqueConsecutive(W)
    W = W([true; any(diff(W, 1, 1) ~= 0, 2)], :);
end

function idx = activeWaypointIndex(xs, ys, W)
% index of the active waypoint, advancing monotonically along W
    tolm = 1e-3; k = 1; idx = ones(numel(xs), 1);
    for i = 1:numel(xs)
        while k < size(W,1) && hypot(xs(i) - W(k+1,1), ys(i) - W(k+1,2)) < tolm ...
                            && hypot(xs(i) - W(k,1),   ys(i) - W(k,2))   >= tolm
            k = k + 1;
        end
        idx(i) = k;
    end
end

function d = segmentDistance(P, A, B)
    AB = B - A; L2 = AB*AB.';
    if L2 == 0, d = hypot(P(:,1) - A(1), P(:,2) - A(2)); return; end
    s = min(max(((P - A)*AB.')/L2, 0), 1);
    Q = A + s*AB;
    d = hypot(P(:,1) - Q(:,1), P(:,2) - Q(:,2));
end

function [cte, idx] = crossTrack(x, y, xs, ys, W)
    idx = activeWaypointIndex(xs, ys, W);
    cte = nan(numel(x), 1); P = [x(:) y(:)];
    for k = 2:size(W,1)
        s = idx == k;
        if any(s), cte(s) = segmentDistance(P(s,:), W(k-1,:), W(k,:)); end
    end
end

function P = pathMetrics(R, W, mask, dT, wp_tol)
    x  = R.odom_x(mask);  y = R.odom_y(mask);
    xs = R.x_set_step(mask); ys = R.y_set_step(mask);
    gr = R.goal_reached(mask);
    [cte, idx] = crossTrack(x, y, xs, ys, W);
    drive = gr == 0 & isfinite(cte);
    c = cte(drive);
    P.cte_rms = sqrt(mean(c.^2)); P.cte_mean = mean(c); P.cte_p95 = pctl(c, 95); P.cte_max = max(c);
    P.cte_rms_all = sqrt(mean(cte(isfinite(cte)).^2));
    if idx(end) < size(W,1)
        warning("%s: active waypoint ended at %d of %d.", R.bag_name, idx(end), size(W,1));
    end
    % completion: waypoint k (k >= 2) counts if the robot came within wp_tol while k was
    % active or within 2 s after the switch to k+1 (switch and arrival share one cycle)
    n_wp = size(W,1) - 1; reached = false(n_wp,1); dmin = nan(n_wp,1);
    t_complete = NaN; n2 = round(2/dT);
    for k = 2:size(W,1)
        win = idx == k; last = find(win, 1, "last");
        if isempty(last), continue; end
        win(last+1:min(last+n2, numel(win))) = true;
        d = hypot(x(win) - W(k,1), y(win) - W(k,2));
        dmin(k-1) = min(d); reached(k-1) = dmin(k-1) <= wp_tol;
        if k == size(W,1)
            ii = find(idx == k & hypot(x - W(k,1), y - W(k,2)) <= wp_tol, 1, "first");
            if ~isempty(ii), t_complete = (ii - 1)*dT; end
        end
    end
    P.n_wp = n_wp; P.n_reached = sum(reached); P.d_wp_max = max(dmin); P.t_complete = t_complete;
    P.dmin = dmin;
    % stop error: mean distance to the waypoint that was active just before each
    % goal_reached block (the robot dwells there and does not move)
    d  = diff([0; gr(:) ~= 0; 0]); st = find(d == 1); en = find(d == -1) - 1;
    stop = [];
    for b = 1:numel(st)
        if st(b) < 2, continue; end
        k = idx(st(b) - 1);
        if k < 2, continue; end
        stop(end+1, 1) = mean(hypot(x(st(b):en(b)) - W(k,1), y(st(b):en(b)) - W(k,2))); %#ok<AGROW>
    end
    P.stop = stop;
end

function [rt, n_gate, n_zero, n_bnd, parts, fb] = runtimeSamples(R, drop_zeros, is_neuro)
% ctrl_runtime messages while goal_reached == false and do_auto_nav == true.
% Neuro-NMPC: plus segmenter_runtime and fallback_runtime of the same step.
    t  = R.raw.ctrl_runtime.t; v = R.raw.ctrl_runtime.y(:);
    if is_neuro
        assert(~isempty(R.raw.segmenter_runtime.t) && ~isempty(R.raw.fallback_runtime.t) && ...
            ~isempty(R.raw.smc_fallback_active.t), "Missing supervisor topics in %s", R.bag_name);
    end
    seg = nearestq(R.raw.segmenter_runtime.t, R.raw.segmenter_runtime.y, t);
    fbr = nearestq(R.raw.fallback_runtime.t,  R.raw.fallback_runtime.y,  t);
    fbf = nearestq(R.raw.smc_fallback_active.t, double(R.raw.smc_fallback_active.y), t);
    gr = zoh(R.raw.goal_reached.t, double(R.raw.goal_reached.y), t);
    nv = zoh(R.raw.do_auto_nav.t,  double(R.raw.do_auto_nav.y),  t);
    gate   = gr == 0 & nv ~= 0;
    n_gate = sum(gate);
    n_bnd  = sum(gr ~= 0 & nv ~= 0 & v > 0);   % one-cycle offsets at the waypoint switches
    keep   = gate;
    n_zero = sum(v(gate) <= 0);
    if drop_zeros, keep = gate & v > 0; end
    parts  = [v(keep) seg(keep) fbr(keep)];
    fb     = fbf(keep) ~= 0;
    if is_neuro, rt = sum(parts, 2); else, rt = v(keep); end
end

function yq = nearestq(t, y, tq)
% value of the message closest in time (the topics of one control step are published together)
    if isempty(t), yq = zeros(size(tq)); return; end
    t = t(:); y = y(:);
    if numel(t) == 1, yq = repmat(y, size(tq)); return; end
    [t, iu] = unique(t); y = y(iu);
    idx = interp1(t, (1:numel(t)).', tq, "nearest", "extrap");
    yq = y(idx); yq = yq(:);
end

function st = describe(x)
    x = x(isfinite(x));
    st.n = numel(x);
    if isempty(x)
        [st.mean, st.sd, st.median, st.p95, st.p99, st.max] = deal(NaN); return;
    end
    st.mean = mean(x); st.sd = std(x); st.median = median(x);
    st.p95 = pctl(x, 95); st.p99 = pctl(x, 99); st.max = max(x);
end

function q = pctl(x, p)
% percentile, linear interpolation between order statistics (Hyndman-Fan type 7)
    x = sort(x(isfinite(x))); n = numel(x);
    if n == 0, q = NaN; return; end
    h = (n - 1)*p/100 + 1; lo = floor(h); hi = min(lo + 1, n);
    q = x(lo) + (h - lo)*(x(hi) - x(lo));
end

function exportFigure(f, base, do_export)
    if ~do_export, return; end
    savefig(f, base + ".fig");
    exportgraphics(f, base + ".png", "Resolution", 600);
    exportgraphics(f, base + ".pdf", "ContentType", "vector");
end

function [tsec, y] = readTopicAsSecondsRobust(bag, topicName, kind)
    tsec = []; y = [];
    try
        sel = select(bag, "Topic", topicName);
    catch
        return;
    end
    if height(sel.MessageList) == 0, return; end
    tcol = sel.MessageList.Time;
    if isdatetime(tcol),     tsec = posixtime(tcol);
    elseif isduration(tcol), tsec = seconds(tcol);
    else,                    tsec = scaleTimeNumericToSeconds(double(tcol));
    end
    try
        msgs = readMessages(sel, "DataFormat", "struct");
    catch
        msgs = readMessages(sel);
    end
    y = zeros(numel(msgs), 1);
    for k = 1:numel(msgs)
        v = getField(msgs{k}, "data", "Data");
        if kind == "bool", y(k) = double(logical(v)); else, y(k) = double(v); end
    end
end

function tsec = scaleTimeNumericToSeconds(tnum)
    tmax = max(tnum); d = diff(tnum); dmed = median(d(isfinite(d) & d ~= 0));
    if tmax > 1e16 || dmed > 1e7,     tsec = tnum/1e9;
    elseif tmax > 1e13 || dmed > 1e4, tsec = tnum/1e6;
    elseif tmax > 1e10 || dmed > 10,  tsec = tnum/1e3;
    else,                             tsec = tnum;
    end
end

function v = getField(s, lowerName, upperName)
    if isfield(s, lowerName), v = s.(lowerName); return; end
    if isfield(s, upperName), v = s.(upperName); return; end
    if isfield(s, "value")
        if isfield(s.value, lowerName), v = s.value.(lowerName); return; end
        if isfield(s.value, upperName), v = s.value.(upperName); return; end
    end
    error("Message struct missing '%s'/'%s'.", lowerName, upperName);
end
