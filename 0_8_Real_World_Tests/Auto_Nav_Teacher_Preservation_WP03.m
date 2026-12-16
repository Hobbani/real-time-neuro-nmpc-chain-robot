function Auto_Nav_Teacher_Preservation_WP03(campaign_folder)
% Author: Hobbani
% Teacher-policy preservation on the robot, Campaigns 2 and 3.
% Pass "2026-11-29" for the 60 network-only baseline runs or "2026-12-05" for Campaign 3.
% Uses the 90 outdoor runs of Sec. 4.4 (5 scenarios x 3 controllers x 6 repeats).
% Firmware of 3 Dec: the network sees the active target of the waypoint segmentation
% (/wp_segmenter_x|y, d_max = 20 m), and the sliding-mode fallback takes over when the
% heading monitor rejects the network. The replay therefore uses the segmenter target as
% goal on the Neuro-NMPC runs, and the Neuro replay check compares with the raw network
% output (/v_*_nn_raw). On the teacher runs, the goal is the waypoint the teacher drives to.
%
% A) Open-loop imitation. The deployed network (nn1layer_best_trainlm.m, the
%    student of the Nested-NMPC) is replayed offline on the states that the
%    two teachers visited on the robot. Its command is compared with the
%    command that the teacher actually sent in the same cycle:
%      - on Nested-NMPC runs:   student vs. its own teacher
%      - on Terminal-NMPC runs: student vs. the other teacher
%      - on Neuro-NMPC runs:    replay check against the November command or December network output
%    Inputs as in Prepare_XY_NN.m: [dist_to_goal, e_theta, v_L, v_R] with the
%    filtered measured chain velocities, normalised with Xmin/Xmax of
%    nested_nmpc_training_norm.mat. The November firmware uses the previous
%    sample (lag_samples = 1), the December firmware the same cycle (lag_samples = 0). Output clipped to +-v_max as on the robot.
%    Samples: goal_reached false and a non-zero teacher command.
%
% B) Closed-loop behaviour. Per departure turn (a segment whose initial heading
%    error to the new waypoint exceeds turn_thr):
%      align time / distance: until |e_theta| < align_thr for the first time
%      speed in the turn:     mean planar speed (odometry) until alignment
%      peak yaw rate:         max |d theta/dt| (odom_theta) over the segment
%      CTE in the turn:       max distance to the segment line before alignment
%      command TV:            sum |du_L| + |du_R| over the segment per metre driven
%    Path distance between two runs: symmetric mean nearest-point distance of
%    the driven paths (goal_reached false). Reported for Neuro-Nested,
%    Neuro-Terminal and Nested-Terminal over all 36 run pairs.
%
% Output (in out_folder):
%   Fig_WP03_Preservation_HW.{fig,png,pdf}  1x2 figure
%     (a) open-loop command RMSE of the student on Nested and Terminal states
%     (b) departure-turn signature: turn length vs. speed in the turn, every run
%   Table_WP03_HW.tex          compact table for the manuscript
%   WP03_HW_openloop_per_run.csv, WP03_HW_turns_per_run.csv, WP03_HW_summary.csv
%
% Own bag cache in out_folder/cache (the Sec. 4.4 cache lacks the filtered chain velocities).
% R2022b+ with ROS Toolbox (ros2bagreader). No Statistics Toolbox.

arguments
    campaign_folder (1,1) string {mustBeMember(campaign_folder, ["2026-11-29","2026-12-05"])} = "2026-12-05"
end
supervised = campaign_folder == "2026-12-05";
scenarios = 0:(3 + supervised);
repeats = 5 + supervised;

%% ---------- CONFIG ----------
out_folder      = "WP03_" + campaign_folder;
use_cache       = true;
export_figs     = true;

keep_modes  = [3 4 5];                   % 3: Terminal, 4: Nested, 5: Neuro
dT          = 0.1;
v_max       = 0.4;
lag_samples = double(~supervised);                         % 5 Dec firmware: same cycle (29 Nov: 1)
turn_thr    = 0.3;                       % [rad] initial heading error of a departure turn
align_thr   = 0.1;                       % [rad] heading error that ends the turn
min_seg_len = 0.5;                       % [m]
norm_file   = fullfile("..", "0_1_Measurements_Nested", "nested_nmpc_training_norm.mat");

ctrl_short = ["Terminal","Nested","Neuro"];
Colors = [0.00 0.60 0.00;                % Terminal: green
          0.00 0.00 1.00;                % Nested:   blue
          0.00 0.00 0.00];               % Neuro:    black
title_fntsz = 18; legend_fntsz = 17; label_fntsz = 16; ticks_fntsz = 16;

topicSpecs = [ ...
    struct("key","ctrl_mode",          "name","/ctrl_mode",            "type","float"); ...
    struct("key","do_auto_nav",        "name","/do_auto_nav",          "type","bool" ); ...
    struct("key","driven_dist",        "name","/driven_dist",          "type","float"); ...
    struct("key","left_ctrl_vel_set",  "name","/left_ctrl_vel_set",    "type","float"); ...
    struct("key","right_ctrl_vel_set", "name","/right_ctrl_vel_set",   "type","float"); ...
    struct("key","left_motor_vel_f",   "name","/left_motor_vel_f",     "type","float"); ...
    struct("key","right_motor_vel_f",  "name","/right_motor_vel_f",    "type","float"); ...
    struct("key","odom_theta",         "name","/odom_theta",           "type","float"); ...
    struct("key","odom_x",             "name","/odom_x",               "type","float"); ...
    struct("key","odom_y",             "name","/odom_y",               "type","float"); ...
    struct("key","x_set",              "name","/x_set",                "type","float"); ...
    struct("key","y_set",              "name","/y_set",                "type","float"); ...
    struct("key","goal_reached",       "name","/goal_reached",         "type","bool" ); ...
    struct("key","wp_segmenter_x",     "name","/wp_segmenter_x",       "type","float"); ...
    struct("key","wp_segmenter_y",     "name","/wp_segmenter_y",       "type","float"); ...
    struct("key","v_left_nn_raw",      "name","/v_left_nn_raw",        "type","float"); ...
    struct("key","v_right_nn_raw",     "name","/v_right_nn_raw",       "type","float"); ...
    struct("key","smc_fallback_active","name","/smc_fallback_active",  "type","bool" ) ...
];
nsc = numel(scenarios);

if ~exist(out_folder, "dir"), mkdir(out_folder); end
cache_folder = fullfile(out_folder, "cache");
if ~exist(cache_folder, "dir"), mkdir(cache_folder); end

N = load(norm_file, "Xmin", "Xmax");
Xmin = N.Xmin(:).'; Xmax = N.Xmax(:).';

%% ===================== LOAD ALL BAGS =====================
runs = struct([]);
for s = 1:numel(scenarios)
    scenario = scenarios(s);
    bagDirs  = dir(fullfile(campaign_folder, "sc" + scenario, "sc" + scenario + "_auto_nav_ctrl*"));
    bagDirs  = bagDirs([bagDirs.isdir]);
    for i = 1:numel(bagDirs)
        tok = regexp(bagDirs(i).name, '^sc\d+_auto_nav_ctrl(\d+)_\w+?_(\d{8}_\d{6})$', 'tokens', 'once');
        if isempty(tok), continue; end
        mode = str2double(tok{1});
        if ~ismember(mode, keep_modes), continue; end
        R = loadRun(fullfile(bagDirs(i).folder, bagDirs(i).name), bagDirs(i).name, ...
                    cache_folder, use_cache, topicSpecs, dT);
        if isempty(R), continue; end
        r = numel(runs) + 1;
        runs(r).scenario = scenario + 1;           % 1..5 as in the paper
        runs(r).mode     = mode;
        runs(r).ctrl     = ctrl_short(mode - 2);
        runs(r).stamp    = string(tok{2});
        runs(r).R        = R;
        fprintf("  loaded sc%d %-8s %s\n", scenario + 1, runs(r).ctrl, runs(r).stamp);
    end
end
fprintf("%d runs loaded.\n", numel(runs));

for sc = 1:nsc
    for mode = keep_modes
        assert(nnz([runs.scenario] == sc & [runs.mode] == mode) == repeats, ...
            "Unexpected run count for scenario %d, controller %d", sc, mode);
    end
end

%% ===================== A: OPEN-LOOP REPLAY =====================
OL = table();
pooled = struct();
for r = 1:numel(runs)
    R = runs(r).R;
    [X, U_teacher, keep] = replayInputs(R, lag_samples, supervised && runs(r).mode == 5);
    Xn = 2*(X - Xmin)./(Xmax - Xmin) - 1;
    U_student = min(max(nn1layer_best_trainlm(Xn.').', -v_max), v_max);
    E = U_student(keep,:) - U_teacher(keep,:);
    T = U_teacher(keep,:);
    m = rowStats(E, T);
    OL = [OL; table(runs(r).scenario, runs(r).ctrl, runs(r).stamp, size(E,1), ...
        m.rmse(1), m.rmse(2), m.mae(1), m.mae(2), m.r2(1), m.r2(2), m.p95(1), m.p95(2), ...
        'VariableNames', ["scenario","states_of","run","n","rmse_L","rmse_R","mae_L","mae_R", ...
                          "r2_L","r2_R","p95_L","p95_R"])]; %#ok<AGROW>
    key = char(runs(r).ctrl);
    if ~isfield(pooled, key), pooled.(key) = struct("E", [], "T", [], "X", []); end
    pooled.(key).E = [pooled.(key).E; E];
    pooled.(key).T = [pooled.(key).T; T];
    pooled.(key).X = [pooled.(key).X; X(keep,:)];
end
writetable(OL, fullfile(out_folder, "WP03_HW_openloop_per_run.csv"));

fprintf("\n=== A: open-loop replay of the deployed network (mean +- SD over runs) ===\n");
fprintf("sc  states of   n     RMSE_L          RMSE_R          R2_L     R2_R\n");
for sc = 1:nsc
    for c = ctrl_short
        S = OL(OL.scenario == sc & OL.states_of == c, :);
        fprintf("%d   %-9s %5.0f  %.4f+-%.4f  %.4f+-%.4f  %7.4f  %7.4f\n", sc, c, mean(S.n), ...
            mean(S.rmse_L), sd(S.rmse_L), mean(S.rmse_R), sd(S.rmse_R), mean(S.r2_L), mean(S.r2_R));
    end
end
fprintf("pooled over all scenarios:\n");
for c = ctrl_short
    P = pooled.(char(c)); m = rowStats(P.E, P.T);
    fprintf("  %-9s n=%6d RMSE %.4f/%.4f  MAE %.4f/%.4f  R2 %.4f/%.4f  P95 %.4f/%.4f  P99 %.4f/%.4f m/s\n", ...
        c, size(P.E,1), m.rmse, m.mae, m.r2, m.p95, m.p99);
end
% where the error sits: heading-error bins (Nested states)
P = pooled.Nested; eb = [0 0.1 0.3 0.6 1.2 pi+0.01];
fprintf("RMSE (both sides) vs |e_theta| on Nested states:\n");
for b = 1:numel(eb)-1
    in = abs(P.X(:,2)) >= eb(b) & abs(P.X(:,2)) < eb(b+1);
    fprintf("  [%.1f, %.1f) rad: %5.1f %% of samples, RMSE %.4f m/s\n", eb(b), eb(b+1), ...
        100*mean(in), sqrt(mean(P.E(in,:).^2, "all")));
end
% same comparison on the common support of both teachers (distance x heading bins)
ed = [0 0.5 1 2 4 8 30]; ee = [0 0.05 0.1 0.2 0.4 0.8 1.6 pi+0.01];
num_n = 0; num_t = 0; w = 0;
for i = 1:numel(ed)-1
    for j = 1:numel(ee)-1
        inN = binMask(pooled.Nested.X,   ed(i), ed(i+1), ee(j), ee(j+1));
        inT = binMask(pooled.Terminal.X, ed(i), ed(i+1), ee(j), ee(j+1));
        if sum(inN) >= 30 && sum(inT) >= 30
            num_n = num_n + sum(inN)*mean(pooled.Nested.E(inN,:).^2, "all");
            num_t = num_t + sum(inN)*mean(pooled.Terminal.E(inT,:).^2, "all");
            w = w + sum(inN);
        end
    end
end
fprintf("Common support (%.1f %% of Nested samples): RMSE on Nested states %.4f, on Terminal states %.4f m/s\n", ...
    100*w/size(pooled.Nested.X,1), sqrt(num_n/w), sqrt(num_t/w));

%% ===================== B: CLOSED-LOOP BEHAVIOUR =====================
TU = table();
for r = 1:numel(runs)
    seg = turnMetrics(runs(r).R, turn_thr, align_thr, min_seg_len);
    runs(r).seg = seg;
    turns = seg([seg.e0] > turn_thr);
    TU = [TU; table(runs(r).scenario, runs(r).ctrl, runs(r).stamp, numel(turns), ...
        mean([turns.align_t]), mean([turns.align_d]), mean([turns.v_turn], "omitnan"), ...
        mean([turns.w_peak]), mean([turns.cte_turn]), mean([turns.tv_per_m]), ...
        'VariableNames', ["scenario","ctrl","run","n_turns","align_t","align_d","v_turn", ...
                          "w_peak","cte_turn","tv_per_m"])]; %#ok<AGROW>
end
writetable(TU, fullfile(out_folder, "WP03_HW_turns_per_run.csv"));

fprintf("\n=== B: departure turns (mean +- SD over runs) ===\n");
fprintf("sc ctrl      turns align_t[s]   align_d[m]   v_turn[m/s]  w_peak[rad/s] CTE_turn[m]  TV[1/m]\n");
for sc = 1:nsc
    for c = ctrl_short
        S = TU(TU.scenario == sc & TU.ctrl == c, :);
        fprintf("%d  %-9s %3.0f  %5.2f+-%4.2f  %5.2f+-%4.2f  %5.3f+-%5.3f  %5.2f+-%4.2f  %5.3f+-%5.3f  %4.2f+-%4.2f\n", ...
            sc, c, mean(S.n_turns), mean(S.align_t), sd(S.align_t), mean(S.align_d), sd(S.align_d), ...
            mean(S.v_turn), sd(S.v_turn), mean(S.w_peak), sd(S.w_peak), ...
            mean(S.cte_turn), sd(S.cte_turn), mean(S.tv_per_m), sd(S.tv_per_m));
    end
end

fprintf("\n=== B: path distance between controllers [m] (mean over run pairs) ===\n");
PD = table();
for sc = 1:nsc
    paths = struct();
    for c = ctrl_short
        idx = find([runs.scenario] == sc & [runs.ctrl] == c);
        paths.(char(c)) = arrayfun(@(k) drivenPath(runs(k).R), idx, "UniformOutput", false);
    end
    d_nn = pairDistance(paths.Neuro,  paths.Nested);
    d_nt = pairDistance(paths.Neuro,  paths.Terminal);
    d_tt = pairDistance(paths.Nested, paths.Terminal);
    d_in = pairDistance(paths.Neuro,  []);
    fprintf("%d  Neuro-Nested %.3f  Neuro-Terminal %.3f  Nested-Terminal %.3f  within Neuro %.3f\n", ...
        sc, d_nn, d_nt, d_tt, d_in);
    PD = [PD; table(sc, d_nn, d_nt, d_tt, d_in, 'VariableNames', ...
        ["scenario","neuro_nested","neuro_terminal","nested_terminal","within_neuro"])]; %#ok<AGROW>
end

%% ===================== SUMMARY, TABLE, FIGURE =====================
SUM = table();
for sc = 1:nsc
    A_n = OL(OL.scenario == sc & OL.states_of == "Nested", :);
    A_t = OL(OL.scenario == sc & OL.states_of == "Terminal", :);
    row = table(sc, mean((A_n.rmse_L + A_n.rmse_R)/2), mean((A_t.rmse_L + A_t.rmse_R)/2), ...
        'VariableNames', ["scenario","ol_rmse_nested_states","ol_rmse_terminal_states"]);
    for c = ctrl_short
        S = TU(TU.scenario == sc & TU.ctrl == c, :);
        row.("align_d_" + c)  = mean(S.align_d);
        row.("v_turn_" + c)   = mean(S.v_turn);
        row.("cte_turn_" + c) = mean(S.cte_turn);
    end
    row = [row, PD(PD.scenario == sc, 2:end)]; %#ok<AGROW>
    SUM = [SUM; row]; %#ok<AGROW>
end
writetable(SUM, fullfile(out_folder, "WP03_HW_summary.csv"));
writeLatexWP03(fullfile(out_folder, "Table_WP03_HW.tex"), SUM);

f = figure("Color","w", "Units","centimeters", "Position",[2 2 34 13]);
tl = tiledlayout(f, 1, 2, "TileSpacing","compact", "Padding","compact");

% (a) open-loop RMSE per run, own teacher vs other teacher
ax = nexttile(tl); hold(ax, "on"); grid(ax, "on"); grid(ax, "minor"); box(ax, "on");
offs = [-0.15 0.15]; src = ["Nested","Terminal"]; colA = Colors([2 1],:); hA = gobjects(1,2);
for k = 1:2
    S = OL(OL.states_of == src(k), :);
    hA(k) = plot(ax, S.scenario + offs(k), (S.rmse_L + S.rmse_R)/2, "o", "MarkerSize", 8, ...
        "MarkerFaceColor", colA(k,:), "MarkerEdgeColor", colA(k,:));
end
xlim(ax, [0.5 nsc + 0.5]); ylim(ax, [0 0.14]); xticks(ax, 1:nsc); yticks(ax, 0:0.02:0.14);
xlabel(ax, "Scenario", "FontSize", label_fntsz);
ylabel(ax, "Command RMSE of the student [m/s]", "FontSize", label_fntsz);
title(ax, "(a) Open-loop imitation on the robot", "FontSize", title_fntsz, "FontWeight", "normal");
legend(ax, hA, ["On Nested-NMPC states (own teacher)","On Terminal-NMPC states"], ...
    "Location","northoutside", "Orientation","horizontal", "FontSize", legend_fntsz - 3, "Box", "off");
ax.FontSize = ticks_fntsz;

% (b) turn signature: turn length vs speed in the turn, one marker per run
%     colour = controller, marker shape = scenario; two legends so that neither
%     attribute has to be guessed from the other
ax = nexttile(tl); hold(ax, "on"); grid(ax, "on"); grid(ax, "minor"); box(ax, "on");
mks = ["o","s","^","d","v"];
for c = 1:3
    for sc = 1:nsc
        S = TU(TU.scenario == sc & TU.ctrl == ctrl_short(c), :);
        if supervised && c == 3   % Neuro-NMPC hollow and larger: it lies on top of Terminal-NMPC with the fallback
            plot(ax, S.align_d, S.v_turn, mks(sc), "MarkerSize", 11, "LineWidth", 1.6, ...
                "MarkerFaceColor", "none", "MarkerEdgeColor", Colors(c,:), "HandleVisibility", "off");
        else
            plot(ax, S.align_d, S.v_turn, mks(sc), "MarkerSize", 8, ...
                "MarkerFaceColor", Colors(c,:), "MarkerEdgeColor", Colors(c,:), "HandleVisibility", "off");
        end
    end
end
if supervised
    xlim(ax, [0 1.2]); ylim(ax, [0 0.25]);
    text(ax, 0.03, 0.105, ["on the spot:", "Terminal-NMPC and", "Neuro-NMPC (fallback)"], ...
        "FontSize", ticks_fntsz - 2, "Color", [0.25 0.25 0.25], "VerticalAlignment", "bottom");
    text(ax, 0.47, 0.236, "turn while driving: Nested-NMPC", "FontSize", ticks_fntsz - 2, "Color", Colors(2,:));
else
    xlim(ax, [0 2.6]); ylim(ax, [0 0.3]);
end
xlabel(ax, "Distance driven until aligned [m]", "FontSize", label_fntsz);
ylabel(ax, "Mean speed in the turn [m/s]", "FontSize", label_fntsz);
title(ax, "(b) Departure turns (one marker per run)", "FontSize", title_fntsz, "FontWeight", "normal");
ax.FontSize = ticks_fntsz;
% legend 1: controller = colour (line swatches, no marker shape)
hC = gobjects(1,3);
for c = 1:3
    hC(c) = plot(ax, NaN, NaN, "-", "Color", Colors(c,:), "LineWidth", 6);
end
lgC = legend(ax, hC, ["Terminal-NMPC","Nested-NMPC","Neuro-NMPC"], "Location","southeast", ...
    "FontSize", legend_fntsz - 3, "Box", "off");
title(lgC, "Controller");
% legend 2: scenario = marker shape (hollow grey markers), on an invisible overlay axes
ax2 = axes(tl); ax2.Layout.Tile = 2; hold(ax2, "on"); ax2.Visible = "off";
hS = gobjects(1,nsc);
for sc = 1:nsc
    hS(sc) = plot(ax2, NaN, NaN, mks(sc), "MarkerSize", 8, "MarkerFaceColor", "w", ...
        "MarkerEdgeColor", [0.3 0.3 0.3], "LineWidth", 1.2);
end
lgS = legend(ax2, hS, string(1:nsc), "FontSize", legend_fntsz - 3, "Box", "off");
title(lgS, "Scenario");
drawnow;
lgS.Units = lgC.Units;
lgS.Position = [lgC.Position(1) - lgS.Position(3) - 0.01, lgC.Position(2), lgS.Position(3:4)];
exportFigure(f, fullfile(out_folder, "Fig_WP03_Preservation_HW"), export_figs);

fprintf("\nDone. Outputs in %s\n", out_folder);


%% ===================== LOCAL FUNCTIONS =====================
end

function R = loadRun(bagFolder, name, cache_folder, use_cache, topicSpecs, dT)
    cache_mat = fullfile(cache_folder, name + ".mat");
    if use_cache && isfile(cache_mat)
        L = load(cache_mat, "R"); R = L.R; return;
    end
    R = loadAndSyncBag(bagFolder, topicSpecs, dT);
    if ~isempty(R), save(cache_mat, "R"); end
end

function [X, U, keep] = replayInputs(R, lag, is_neuro)
% network inputs lag cycles before the command; teacher command in the same cycle.
% Goal: on teacher runs the waypoint the teacher drives to (x_set/y_set); on Neuro-NMPC
% runs the active target of the waypoint segmentation, which the network saw. The two
% differ only on the legs longer than d_max (Scenario 5).
% Neuro-NMPC: reference = raw network output on the steps without fallback.
    n  = numel(R.t);
    gx = R.x_set; gy = R.y_set;
    if is_neuro && ~all(isnan(R.wp_seg_step_x)), gx = R.wp_seg_step_x; gy = R.wp_seg_step_y; end
    dx = gx - R.odom_x; dy = gy - R.odom_y;
    d  = hypot(dx, dy);
    eth = angle(exp(1i*(atan2(dy, dx) - R.odom_theta)));
    Xf = [d, eth, R.left_motor_vel_f, R.right_motor_vel_f];
    X  = [repmat(Xf(1,:), lag, 1); Xf(1:n-lag, :)];
    U  = [R.left_ctrl_vel_set, R.right_ctrl_vel_set];
    keep = R.goal_reached == 0 & R.do_auto_nav ~= 0 & any(U ~= 0, 2);
    if is_neuro
        U = min(max([R.v_left_nn_raw, R.v_right_nn_raw], -0.4), 0.4);
        keep = keep & R.smc_fallback_active == 0;
    end
    keep(1:lag) = false;
end

function m = rowStats(E, T)
    m.rmse = sqrt(mean(E.^2, 1));
    m.mae  = mean(abs(E), 1);
    m.r2   = 1 - sum(E.^2, 1)./sum((T - mean(T, 1)).^2, 1);
    m.p95  = [pctl(abs(E(:,1)), 95), pctl(abs(E(:,2)), 95)];
    m.p99  = [pctl(abs(E(:,1)), 99), pctl(abs(E(:,2)), 99)];
end

function in = binMask(X, d0, d1, e0, e1)
    in = X(:,1) >= d0 & X(:,1) < d1 & abs(X(:,2)) >= e0 & abs(X(:,2)) < e1;
end

function seg = turnMetrics(R, turn_thr, align_thr, min_seg_len) %#ok<INUSL>
% one entry per segment of constant active waypoint with goal_reached false
    t = R.t; x = R.odom_x; y = R.odom_y; th = unwrap(R.odom_theta);
    w = gradient(th)./gradient(t);
    v = hypot(gradient(x), gradient(y))./gradient(t);
    uL = R.left_ctrl_vel_set; uR = R.right_ctrl_vel_set;
    act = R.goal_reached == 0 & R.do_auto_nav ~= 0;
    xs = R.x_set_step; ys = R.y_set_step;
    seg = struct("e0", {}, "L", {}, "align_t", {}, "align_d", {}, "v_turn", {}, ...
                 "w_peak", {}, "cte_turn", {}, "tv_per_m", {});
    i = 1; n = numel(t); prevGoal = [];
    while i <= n
        if ~act(i), i = i + 1; continue; end
        j = i;
        while j < n && act(j+1) && xs(j+1) == xs(i) && ys(j+1) == ys(i), j = j + 1; end
        g = [xs(i) ys(i)];
        if j - i > 20
            if isempty(prevGoal), a = [x(i) y(i)]; else, a = prevGoal; end
            L = norm(g - a);
            if L >= min_seg_len
                P = [x(i:j) y(i:j)];
                nrm = [-(g(2)-a(2)) g(1)-a(1)]/L;
                cte = abs((P - a)*nrm.');
                eth = angle(exp(1i*(atan2(g(2) - P(:,2), g(1) - P(:,1)) - R.odom_theta(i:j))));
                al = find(abs(eth) < align_thr, 1, "first"); if isempty(al), al = numel(eth); end
                sl = [0; cumsum(hypot(diff(P(:,1)), diff(P(:,2))))];
                tv = sum(abs(diff(uL(i:j)))) + sum(abs(diff(uR(i:j))));
                k = numel(seg) + 1;
                seg(k).e0 = abs(eth(1)); seg(k).L = L;
                seg(k).align_t = t(i+al-1) - t(i); seg(k).align_d = sl(al);
                if al > 1, seg(k).v_turn = mean(v(i:i+al-1)); else, seg(k).v_turn = NaN; end
                seg(k).w_peak = max(abs(w(i:j)));
                seg(k).cte_turn = max(cte(1:al));
                seg(k).tv_per_m = tv/max(sl(end), 1e-3);
            end
            prevGoal = g;
        end
        i = j + 1;
    end
end

function P = drivenPath(R)
    m = R.goal_reached == 0 & R.do_auto_nav ~= 0;
    P = [R.odom_x(m) R.odom_y(m)];
end

function d = pairDistance(A, B)
% mean symmetric nearest-point distance over all run pairs (within A if B is empty)
    v = [];
    if isempty(B)
        for i = 1:numel(A), for j = i+1:numel(A), v(end+1) = symDist(A{i}, A{j}); end, end %#ok<AGROW>
    else
        for i = 1:numel(A), for j = 1:numel(B), v(end+1) = symDist(A{i}, B{j}); end, end %#ok<AGROW>
    end
    d = mean(v);
end

function d = symDist(A, B)
    d = 0.5*(mean(nearest(A, B)) + mean(nearest(B, A)));
end

function dmin = nearest(A, B)
    dmin = zeros(size(A,1), 1); chunk = 2000;
    for s = 1:chunk:size(A,1)
        e = min(s + chunk - 1, size(A,1));
        D2 = (A(s:e,1) - B(:,1).').^2 + (A(s:e,2) - B(:,2).').^2;
        dmin(s:e) = sqrt(min(D2, [], 2));
    end
end

function writeLatexWP03(fname, S)
    fid = fopen(fname, "w");
    fprintf(fid, "%% generated by Auto_Nav_Teacher_Preservation_WP03.m\n");
    fprintf(fid, "\\begin{tabular}{@{}ccccccccc@{}}\n\\hline\n");
    fprintf(fid, " & \\multicolumn{2}{c}{\\textbf{Open-loop RMSE [m/s]}} & \\multicolumn{3}{c}{\\textbf{Turn length [m]}} & \\multicolumn{3}{c}{\\textbf{Path distance [m]}} \\\\\n");
    fprintf(fid, "\\textbf{Scen.} & Nested & Terminal & Term. & Nested & Neuro & Neuro--Nested & Neuro--Term. & Nested--Term. \\\\\n\\hline\n");
    for k = 1:height(S)
        fprintf(fid, "%d & %.3f & %.3f & %.2f & %.2f & %.2f & %.3f & %.3f & %.3f \\\\\n", S.scenario(k), ...
            S.ol_rmse_nested_states(k), S.ol_rmse_terminal_states(k), ...
            S.align_d_Terminal(k), S.align_d_Nested(k), S.align_d_Neuro(k), ...
            S.neuro_nested(k), S.neuro_terminal(k), S.nested_terminal(k));
    end
    fprintf(fid, "\\hline\n\\end{tabular}\n");
    fclose(fid);
end

function s = sd(x)
    x = x(isfinite(x));
    if numel(x) < 2, s = 0; else, s = sqrt(sum((x - mean(x)).^2)/(numel(x) - 1)); end
end

function q = pctl(x, p)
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

function R = loadAndSyncBag(bagFolder, topicSpecs, dT)
% same synchronisation as Auto_Nav_Repeat_Campaign_Sec44.m (0.1 s grid, linear
% interpolation, zero-order hold for bool topics and for the step-wise setpoints)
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
    if ~any(present), return; end
    firsts = arrayfun(@(k) T_abs.(topicSpecs(k).key)(1),   find(present));
    lasts  = arrayfun(@(k) T_abs.(topicSpecs(k).key)(end), find(present));
    t0 = max(firsts); t1 = min(lasts);
    if t1 <= t0, return; end
    t_abs = (t0:dT:t1).';
    [~, nm] = fileparts(bagFolder);
    R.bag_name = string(nm); R.t = t_abs - t_abs(1);
    for k = 1:numel(topicSpecs)
        key = topicSpecs(k).key; t = T_abs.(key); y = Y.(key);
        if isempty(t), R.(key) = nan(numel(t_abs),1); continue; end
        if topicSpecs(k).type == "bool"
            R.(key) = double(zoh(t, double(y), t_abs) ~= 0);
        elseif numel(t) == 1
            R.(key) = repmat(y, numel(t_abs), 1);
        elseif key == "odom_theta"
            % interpolate the unwrapped heading, so that no sample falls between +pi and -pi
            R.(key) = angle(exp(1i*interp1(t, unwrap(y), t_abs, "linear", "extrap")));
        else
            R.(key) = interp1(t, y, t_abs, "linear", "extrap");
        end
    end
    R.x_set_step = zoh(T_abs.x_set, Y.x_set, t_abs);
    R.y_set_step = zoh(T_abs.y_set, Y.y_set, t_abs);
    R.wp_seg_step_x = zoh(T_abs.wp_segmenter_x, Y.wp_segmenter_x, t_abs);
    R.wp_seg_step_y = zoh(T_abs.wp_segmenter_y, Y.wp_segmenter_y, t_abs);
end

function yq = zoh(t, y, tq)
    if isempty(t), yq = nan(size(tq)); return; end
    if numel(t) == 1, yq = repmat(y(1), size(tq)); return; end
    idx = interp1(t, (1:numel(t)).', tq, "previous");
    idx(tq < t(1))   = 1;
    idx(tq >= t(end)) = numel(t);
    yq = y(idx); yq = yq(:);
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
