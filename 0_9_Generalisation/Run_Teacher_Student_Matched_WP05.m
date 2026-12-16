%% WP05: WP03 simulation repeated with the matched students
% Author: Hobbani
% Copy of 0_4_Stability_Terminal_Neuro/Run_Teacher_Student_Preservation_WP03.m
% with the following changes:
%   - modes 7 and 8 use the matched students of WP05_Split_Normalisation_Retrain.m
%     (both 50 radbas / trainlm, leg-block split, scaling fitted on the training
%     data only). The Simulink model calls the networks by name through
%     interpreted MATLAB Fcn blocks (nn1layer_best_trainlm,
%     terminal_nn1layer_best_trainbr) and reads Xmin/Xmax/XminT/XmaxT from the
%     workspace, so thin wrappers with these names in WP05_sim/net shadow the
%     original functions. The original files are not touched.
%   - the two teachers are not simulated again: their runs are deterministic and
%     are taken from ../0_4_Stability_Terminal_Neuro/WP03_sim/WP03_sim_results.mat
%   - output folder WP05_sim_out, Simulink cache in WP05_sim/slcache
% Run from 0_9_Generalisation after WP05_Split_Normalisation_Retrain.m:
%   matlab -batch "Run_Teacher_Student_Matched_WP05"
%
% Output in WP05_sim_out: closed-loop, path-distance and open-loop CSVs,
% the matched run workspace, table and trajectory figure.

% Check the call stack
st              = dbstack;
if numel(st) > 1
    disp('Simulation script was called from another script or function.');
    % Clean workspace
    clc;
else
    disp('Simulation script was run directly.');
    % Clean workspace
    close all; clc;
end

%% WP05 set-up: matched students shadow the original networks
wp05_dir  = pwd;
net_dir   = fullfile(wp05_dir, "WP05_sim", "net");
if ~exist(net_dir, "dir"), mkdir(net_dir); end
copyfile(fullfile(wp05_dir, "WP05_out", "matched_nested_student.m"),   net_dir);
copyfile(fullfile(wp05_dir, "WP05_out", "matched_terminal_student.m"), net_dir);
writeWrapper(fullfile(net_dir, "nn1layer_best_trainlm.m"), "nn1layer_best_trainlm", "matched_nested_student");
writeWrapper(fullfile(net_dir, "terminal_nn1layer_best_trainbr.m"), "terminal_nn1layer_best_trainbr", "matched_terminal_student");
stab_dir  = fullfile(wp05_dir, "..", "0_4_Stability_Terminal_Neuro");
addpath(stab_dir, "-end");
addpath(net_dir, "-begin");
rehash path;
assert(contains(which("nn1layer_best_trainlm"), "WP05_sim"), "matched network is not first on the path");
Simulink.fileGenControl("set", "CacheFolder", fullfile(wp05_dir, "WP05_sim", "slcache"), ...
    "CodeGenFolder", fullfile(wp05_dir, "WP05_sim", "slcache"), "createDir", true);
WP03ref = load(fullfile(stab_dir, "WP03_sim", "WP03_sim_results.mat"), "sim_results");

% Plot fontsize
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
Colors          = {'g', 'b', 'm', 'k', 'c', [0.929, 0.694, 0.125]};

% Define and load
Kp_l            = 0.093191;
Ki_l            = 1.8638;
Kp_r            = 0.074915;
Ki_r            = 1.4983;
Ts              = 2;
Ks              = 1;
lookahead_d     = 0.3;
goal_tolerance  = 0.3;
wheel_D         = 0.138;
wheel_Sep       = 0.785;
x0              = 0;
y0              = 0;
theta0          = 0;
max_data_pts    = 10000;
max_noise       = 0.05*2;
v_threshold     = 0.05;
v0t_threshold   = 1.0;
v_max           = 0.4;
omega_max       = pi/10;
x_hat_0         = zeros(11,1);
Q0              = 0.001;
R0              = 0.5;
load('Horizion_Chain_Model.mat');
mdl_name        = 'Horizon_Plant_Neuro_NMPC_Stability';

% Load normalization data
M = load(fullfile(wp05_dir, "WP05_out", "WP05_matched_norm.mat"));
Xmin  = M.XminN; Xmax  = M.XmaxN;      % used by the Nested-trained student block
XminT = M.XminT; XmaxT = M.XmaxT;      % used by the Terminal-trained student block

% Control mode
% 1 = no controller
% 2 = Pure Pursuit
% 3 = Multi-Goal Point Stabilization
% 4 = Sliding mode control
% 5 = Terminal-NMPC
% 6 = Nested-NMPC
% 7 = Neuro-NMPC (trained with Nested-NMPC)
% 8 = Neuro-NMPC (trained with Terminal-NMPC)

%% Closed-Loop State-Space Modeling of Chain Dynamics with PI Controllers

A_pi_l              = 1;
B_pi_l              = dT;
C_pi_l              = Ki_l;
D_pi_l              = Kp_l;

A_pi_r              = 1;
B_pi_r              = dT;
C_pi_r              = Ki_r;
D_pi_r              = Kp_r;

A_l_clsd            = [Al-Bl*D_pi_l*Cl Bl*C_pi_l; -B_pi_l*Cl A_pi_l];
B_l_clsd            = [Bl*D_pi_l; B_pi_l];
C_l_clsd            = [Cl 0];
D_l_clsd            = 0;

A_r_clsd            = [Ar-Br*D_pi_r*Cr Br*C_pi_r; -B_pi_r*Cr A_pi_r];
B_r_clsd            = [Br*D_pi_r; B_pi_r];
C_r_clsd            = [Cr 0];
D_r_clsd            = 0;

controllers         = {'Pure Pursuit', 'Multi-Goal', 'Sliding Mode', ...
                       'Terminal-NMPC', 'Nested-NMPC', ...
                       'Neuro-NMPC (Nested)', 'Neuro-NMPC (Terminal)'};

pred_steps_n        = 12;
ctrl_steps_n        = 6;
pred_steps_t        = 12;
ctrl_steps          = 1;
optim_id            = 1;

%% Waypoints
waypoints_0         = [0 0; 4 6;     10 15;  17 18; 19 10;  13 4;   6 2];
waypoints_1         = [0 0; 10 22;   22 22;  28 10; 32 -6;  18 -12; 5 -8];
waypoints_2         = [0 0; -10 -10; 30 -10; 30 30; -10 30; 0 0;    0 0];
label_counts        = [size(waypoints_0,1), 5];

scenario_list       = {waypoints_0, waypoints_1, waypoints_2};
scenario_names      = {'Scenario 1: in-distribution trajectory inside training region', ...
                       'Scenario 2: extrapolation trajectory beyond training region', ...
                       'Scenario 3: large extrapolation box beyond training region'};
Qf_Diag             = [0 0 0 0];
iter_num            = 50;
do_segmenter        = 1;
do_fallback         = 0;
theta_tol           = 0.1;

%% Simulation settings
ctrl_modes_to_run   = [5 6 7 8];   % both teachers, then both students
sim_stop_time       = [260 340 520];
teacher_time_factor = 1.0;          % raise if a teacher has not finished (see completion check)
out_folder          = "WP05_sim_out";
export_figs         = true;
turn_thr            = 0.3;          % [rad] initial heading error of a departure turn
align_thr           = 0.1;          % [rad] heading error that ends the turn

% Preallocate results structure
sim_results = struct();

%% Run all scenarios and all four controllers
if ~exist(out_folder, "dir"), mkdir(out_folder); end
for s = 1:numel(scenario_list)
    scenario_id = s - 1; %#ok<NASGU>
    waypoints   = scenario_list{s};
    fprintf('\n=== %s ===\n', scenario_names{s});
    for k = 1:numel(ctrl_modes_to_run)
        ctrl_mode = ctrl_modes_to_run(k);
        ctrl_name = controllers{ctrl_mode - 1};
        t_stop    = sim_stop_time(s);
        if ctrl_mode <= 6, t_stop = t_stop*teacher_time_factor; end
        if ctrl_mode <= 6
            sim_results(s).ctrl(k) = WP03ref.sim_results(s).ctrl(k);
            fprintf('  %s: taken from the WP03 run\n', ctrl_name);
            continue;
        end
        fprintf('  %s ...\n', ctrl_name);
        assignin('base', 'scenario_id', s - 1);
        assignin('base', 'waypoints',   waypoints);
        assignin('base', 'ctrl_mode',   ctrl_mode);
        load_system(mdl_name);
        sim(mdl_name, [0 t_stop]);

        C = struct();
        C.ctrl_mode = ctrl_mode;  C.ctrl_name = ctrl_name;
        C.t   = simtime(:);       C.x = x_pos(:);        C.y = y_pos(:);
        C.vLa = v_left_act(:);    C.vRa = v_right_act(:);
        C.uL  = v_left_set(:);    C.uR  = v_right_set(:);
        C.e_p = e_p(:);           C.e_theta = e_theta(:);
        C.x_set = x_set(:);       C.y_set = y_set(:);
        C.goal  = goal_check(:);  C.dist  = dist(:);
        C.x_wp_nn   = x_waypoint_nn(:);   C.y_wp_nn   = y_waypoint_nn(:);
        C.x_wp_nn_t = x_waypoint_nn_t(:); C.y_wp_nn_t = y_waypoint_nn_t(:);
        C.uL_nn   = v_left_nn(:);   C.uR_nn   = v_right_nn(:);
        C.uL_nn_t = v_left_nn_t(:); C.uR_nn_t = v_right_nn_t(:);
        sim_results(s).ctrl(k) = C; %#ok<SAGROW>
    end
    sim_results(s).waypoints = waypoints;
    sim_results(s).name      = scenario_names{s};
end
save(fullfile(out_folder, "WP05_sim_results.mat"), "sim_results", "ctrl_modes_to_run", "controllers");

%% Closed-loop metrics
names = ["Terminal-NMPC","Nested-NMPC","Student (Nested)","Student (Terminal)"];
CL = table();
for s = 1:numel(sim_results)
    W = uniqueConsecutive(sim_results(s).waypoints);
    for k = 1:4
        C = sim_results(s).ctrl(k);
        n = min([numel(C.t) numel(C.x) numel(C.y) numel(C.x_set) numel(C.y_set)]);
        mx = calculateControllerMetrics(C.x_set(1:n), C.x(1:n), C.t(1:n));
        my = calculateControllerMetrics(C.y_set(1:n), C.y(1:n), C.t(1:n));
        mo = calculateOverallMetrics(mx, my);
        [cte, idx] = crossTrack(C.x(1:n), C.y(1:n), C.x_set(1:n), C.y_set(1:n), W);
        done = idx(end) == size(W,1) && hypot(C.x(n) - W(end,1), C.y(n) - W(end,2)) <= goal_tolerance + 0.2;
        if ~done
            warning("%s, %s: final waypoint not reached within the simulation time.", ...
                sim_results(s).name, names(k));
        end
        T = turnMetricsSim(C, wheel_Sep, turn_thr, align_thr);
        turns = T([T.e0] > turn_thr);
        CL = [CL; table(s, names(k), mo.R_squared, mo.RMSE, C.dist(end), done, ...
            sqrt(mean(cte(isfinite(cte)).^2)), max(cte), numel(turns), ...
            mean([turns.align_d]), mean([turns.v_turn], "omitnan"), mean([turns.w_peak]), ...
            mean([turns.cte_turn]), mean([turns.tv_per_m]), ...
            'VariableNames', ["scenario","controller","R2","RMSE","distance","finished", ...
            "cte_rms","cte_max","n_turns","align_d","v_turn","w_peak","cte_turn","tv_per_m"])]; %#ok<AGROW>
    end
end
writetable(CL, fullfile(out_folder, "WP05_sim_closed_loop.csv"));
fprintf("\n=== Closed loop (segmentation on, fallback off) ===\n");
disp(CL);

%% Path distance between controllers
PD = table();
pairs = [3 2; 3 1; 4 1; 4 2; 2 1];   % own teacher / other teacher for both students, teachers
pair_names = ["StudentN-Nested","StudentN-Terminal","StudentT-Terminal","StudentT-Nested","Nested-Terminal"];
for s = 1:numel(sim_results)
    row = table(s, 'VariableNames', "scenario");
    for p = 1:size(pairs,1)
        A = drivenPathSim(sim_results(s).ctrl(pairs(p,1)));
        B = drivenPathSim(sim_results(s).ctrl(pairs(p,2)));
        row.(pair_names(p)) = 0.5*(mean(nearestDist(A, B)) + mean(nearestDist(B, A)));
    end
    PD = [PD; row]; %#ok<AGROW>
end
writetable(PD, fullfile(out_folder, "WP05_sim_path_distance.csv"));
fprintf("\n=== Mean path distance [m] ===\n"); disp(PD);

%% Open loop in Scenario 1: both networks on the states of both teachers
s = 1;
nets = {@(Xn) nn1layer_best_trainlm(Xn.').', @(Xn) terminal_nn1layer_best_trainbr(Xn.').'};
mins = {Xmin(:).', XminT(:).'}; maxs = {Xmax(:).', XmaxT(:).'};
net_names = ["Student (Nested)","Student (Terminal)"];
% self-check: replay each network on its own closed-loop run, pick the input lag
own = [3 4]; lag_best = [0 0];
fprintf("\n=== Replay self-check (network on its own closed-loop run, Scenario 1) ===\n");
for j = 1:2
    C = sim_results(s).ctrl(own(j));
    if j == 1, tgt = [C.x_wp_nn C.y_wp_nn]; U = [C.uL_nn C.uR_nn];
    else,      tgt = [C.x_wp_nn_t C.y_wp_nn_t]; U = [C.uL_nn_t C.uR_nn_t]; end
    best = inf;
    for lag = 0:2
        X  = simInputs(C, tgt, lag);
        Uh = nets{j}(2*(X - mins{j})./(maxs{j} - mins{j}) - 1);
        m  = C.goal(1:size(X,1)) == 0; m(1:lag) = false;
        e  = sqrt(mean((Uh(m,:) - U(m,:)).^2, "all"));
        fprintf("  %s, lag %d: RMSE %.2e m/s\n", net_names(j), lag, e);
        if e < best, best = e; lag_best(j) = lag; end
    end
    if best > 5e-3
        warning("Replay of %s does not reproduce its own run (%.2e m/s). Open-loop values are approximate.", ...
            net_names(j), best);
    end
end
OLs = table();
for j = 1:2
    for teacher = [2 1]
        C = sim_results(s).ctrl(teacher);
        X  = simInputs(C, [C.x_set C.y_set], lag_best(j));
        Uh = min(max(nets{j}(2*(X - mins{j})./(maxs{j} - mins{j}) - 1), -v_max), v_max);
        U  = [C.uL(1:size(X,1)) C.uR(1:size(X,1))];
        m  = C.goal(1:size(X,1)) == 0 & any(U ~= 0, 2); m(1:lag_best(j)) = false;
        E  = Uh(m,:) - U(m,:);
        r2 = 1 - sum(E.^2, 1)./sum((U(m,:) - mean(U(m,:), 1)).^2, 1);
        OLs = [OLs; table(net_names(j), names(teacher), sum(m), sqrt(mean(E(:,1).^2)), ...
            sqrt(mean(E(:,2).^2)), r2(1), r2(2), 'VariableNames', ...
            ["network","states_of","n","rmse_L","rmse_R","r2_L","r2_R"])]; %#ok<AGROW>
    end
end
writetable(OLs, fullfile(out_folder, "WP05_sim_open_loop.csv"));
fprintf("\n=== Open loop, Scenario 1 ===\n"); disp(OLs);

writeLatexSim(fullfile(out_folder, "Table_WP05_sim.tex"), CL, PD);

%% Figure: trajectories of all four controllers
% Same layout and legends as row 1 of figure(20) in
% Run_Chain_Model_Terminal_Neuro_NMPC_Stability.m (bottom row of Fig. 18): one legend
% per subplot with R^2, RMSE and driven distance; the Scenario 1 legend also lists the
% training region, the waypoints and the start. The two teachers are added.
col_terminal    = [0.85 0.33 0.10]; % orange, Terminal-NMPC teacher
col_nested      = [0 0 1];          % blue, Nested-NMPC teacher
col_neuro       = [0 0 0];          % black, student trained on Nested-NMPC
col_neuro_t     = [0 1 0];          % green, student trained on Terminal-NMPC
col_box         = [0.6 0.6 0.6];    % gray fill
col_wp_base     = [1 0 0];          % red
col_wp_nn_int   = [0.4940 0.1840 0.5560];   % purple

label_offsets_all = { ...
    [-0.8 0.8; -0.8 1.0; 0.0 1.2; 0.0 1.2; 1.0 0.0; 1.0 -0.8; 0.0 -1.0], ...
    [-1.0 0.8; 1.0 -1.0; -0.5 -1.0; -1.0 -1.2; 1.2 -0.2; 0.0 1.4; -0.4 -1.2], ...
    [-1.2 0.8; -1.0 1.4; 1.4 1.0; 1.2 -1.4; -0.8 -1.2]};
leg_names = ["Terminal-NMPC", "Nested-NMPC", "Matched student (Nested)", "Matched student (Terminal)"];

f = figure(30); clf;
set(f, 'Position', [50 50 2500 650], 'Color', 'w');
for s = 1:numel(sim_results)
    subplot(1,3,s); hold on; grid minor; axis equal;
    W = sim_results(s).waypoints;
    C = sim_results(s).ctrl;

    h_box = patch([0 20 20 0], [0 0 20 20], col_box, ...
          'EdgeColor', col_box, ...
          'LineStyle', '--', ...
          'LineWidth', 1.5, ...
          'FaceAlpha', 0.18);

    h_wp_base = plot(W(:,1), W(:,2), 'o', ...
        'Color', col_wp_base, ...
        'MarkerFaceColor', col_wp_base, ...
        'MarkerSize', 8);

    offs = label_offsets_all{s};
    for kk = 1:min(size(offs,1), size(W,1))
        text(W(kk,1) + offs(kk,1), W(kk,2) + offs(kk,2), sprintf('%d', kk), ...
             'FontSize', 16, 'FontWeight', 'bold', 'Color', 'k', ...
             'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
    end

    % intermediate waypoints of the segmenter (Nested-trained student, as in Fig. 18)
    xWpNN = C(3).x_wp_nn; yWpNN = C(3).y_wp_nn;
    dWp = [true; abs(diff(xWpNN)) > 1e-6 | abs(diff(yWpNN)) > 1e-6];
    xWpUnique = xWpNN(dWp); yWpUnique = yWpNN(dWp);
    isBase = false(size(xWpUnique));
    for ii = 1:numel(xWpUnique)
        isBase(ii) = any(hypot(xWpUnique(ii) - W(:,1), yWpUnique(ii) - W(:,2)) < 1e-6);
    end
    h_wp_int = plot([xWpUnique(~isBase); nan], [yWpUnique(~isBase); nan], 'o', ...
        'Color', col_wp_nn_int, ...
        'MarkerFaceColor', col_wp_nn_int, ...
        'MarkerSize', 8);

    h_term     = plot(C(1).x, C(1).y, '-.', 'Color', col_terminal, 'LineWidth', 2.2);
    h_nest     = plot(C(2).x, C(2).y, ':',  'Color', col_nested,   'LineWidth', 2.6);
    h_neuro    = plot(C(3).x, C(3).y, '-',  'Color', col_neuro,    'LineWidth', 2.2);
    h_neuro_t  = plot(C(4).x, C(4).y, '--', 'Color', col_neuro_t,  'LineWidth', 2.2);

    h_start = plot(W(1,1), W(1,2), 's', ...
        'Color', [0 0.5 0], 'MarkerFaceColor', [0 0.8 0], 'MarkerSize', 8);

    xlabel('X [m]', 'FontSize', label_fntsz);
    ylabel('Y [m]', 'FontSize', label_fntsz);
    title(sprintf('%s', sim_results(s).name), 'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);

    % legend strings with the closed-loop metrics of this scenario
    leg_str = strings(1, 4);
    for k = 1:4
        r = CL(CL.scenario == s & CL.controller == names(k), :);
        leg_str(k) = sprintf('%s \n R^2=%.2f %% , RMSE=%.2f m , Dist.=%.2f m', ...
            leg_names(k), r.R2, r.RMSE, r.distance);
    end
    h_ctrl = [h_term, h_nest, h_neuro, h_neuro_t];
    if s == 1
        legend([h_box, h_ctrl, h_wp_base, h_wp_int, h_start], ...
               [{'Training data region [0,20]x[0,20]'}, cellstr(leg_str), ...
                {'Base waypoints', 'Intermediate NN waypoints', 'Start'}], ...
               'FontSize', legend_fntsz-2, 'Location', 'best');
    else
        legend(h_ctrl, cellstr(leg_str), 'FontSize', legend_fntsz-2, 'Location', 'best');
    end
end
if export_figs
    base = fullfile(out_folder, "Fig_WP05_Matched_Sim");
    savefig(f, base + ".fig");
    exportgraphics(f, base + ".png", "Resolution", 600);
    exportgraphics(f, base + ".pdf", "ContentType", "vector");
end
fprintf("\nDone. Outputs in %s\n", out_folder);


%% ===================== LOCAL FUNCTIONS =====================
function writeWrapper(fname, name, target)
    fid = fopen(fname, "w");
    fprintf(fid, "function y1 = %s(x1)\n%% Author: Hobbani\n%% WP05 wrapper: calls the matched student %s\ny1 = %s(x1);\nend\n", name, target, target);
    fclose(fid);
end

function X = simInputs(C, tgt, lag)
% [dist_to_goal, e_theta, v_L, v_R] one sample before the command
    n  = min([numel(C.x) numel(C.e_theta) numel(C.vLa) size(tgt,1)]);
    d  = hypot(tgt(1:n,1) - C.x(1:n), tgt(1:n,2) - C.y(1:n));
    Xf = [d, C.e_theta(1:n), C.vLa(1:n), C.vRa(1:n)];
    X  = [repmat(Xf(1,:), lag, 1); Xf(1:n-lag, :)];
end

function T = turnMetricsSim(C, wheel_Sep, turn_thr, align_thr) %#ok<INUSD>
% departure turns, same definitions as on the robot; yaw rate and speed from the
% chain velocities (v = (vL+vR)/2, w = (vR-vL)/b), heading error as logged
    n  = min([numel(C.t) numel(C.x) numel(C.e_theta) numel(C.x_set) numel(C.goal)]);
    t = C.t(1:n); x = C.x(1:n); y = C.y(1:n); eth_all = C.e_theta(1:n);
    v = (C.vLa(1:n) + C.vRa(1:n))/2; w = (C.vRa(1:n) - C.vLa(1:n))/wheel_Sep;
    uL = C.uL(1:n); uR = C.uR(1:n);
    act = C.goal(1:n) == 0; xs = C.x_set(1:n); ys = C.y_set(1:n);
    T = struct("e0", {}, "align_d", {}, "v_turn", {}, "w_peak", {}, "cte_turn", {}, "tv_per_m", {});
    i = 1; prevGoal = [];
    while i <= n
        if ~act(i), i = i + 1; continue; end
        j = i;
        while j < n && act(j+1) && xs(j+1) == xs(i) && ys(j+1) == ys(i), j = j + 1; end
        g = [xs(i) ys(i)];
        if j - i > 20
            if isempty(prevGoal), a = [x(i) y(i)]; else, a = prevGoal; end
            L = norm(g - a);
            if L >= 0.5
                P = [x(i:j) y(i:j)]; nrm = [-(g(2)-a(2)) g(1)-a(1)]/L;
                cte = abs((P - a)*nrm.'); eth = eth_all(i:j);
                al = find(abs(eth) < align_thr, 1, "first"); if isempty(al), al = numel(eth); end
                sl = [0; cumsum(hypot(diff(P(:,1)), diff(P(:,2))))];
                k = numel(T) + 1;
                T(k).e0 = abs(eth(1)); T(k).align_d = sl(al);
                if al > 1, T(k).v_turn = mean(abs(v(i:i+al-1))); else, T(k).v_turn = NaN; end
                T(k).w_peak = max(abs(w(i:j))); T(k).cte_turn = max(cte(1:al));
                T(k).tv_per_m = (sum(abs(diff(uL(i:j)))) + sum(abs(diff(uR(i:j)))))/max(sl(end), 1e-3);
            end
            prevGoal = g;
        end
        i = j + 1;
    end
end

function P = drivenPathSim(C)
    n = min([numel(C.x) numel(C.y) numel(C.goal)]);
    m = C.goal(1:n) == 0;
    P = [C.x(m) C.y(m)];
    P = P(1:max(1, round(size(P,1)/5000)):end, :);   % thin very long runs for speed
end

function dmin = nearestDist(A, B)
    dmin = zeros(size(A,1), 1); chunk = 2000;
    for s = 1:chunk:size(A,1)
        e = min(s + chunk - 1, size(A,1));
        D2 = (A(s:e,1) - B(:,1).').^2 + (A(s:e,2) - B(:,2).').^2;
        dmin(s:e) = sqrt(min(D2, [], 2));
    end
end

function W = uniqueConsecutive(W)
    W = W([true; any(diff(W, 1, 1) ~= 0, 2)], :);
end

function idx = activeWaypointIndex(xs, ys, W)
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

function writeLatexSim(fname, CL, PD)
    fid = fopen(fname, "w");
    fprintf(fid, "%% generated by Run_Teacher_Student_Matched_WP05.m\n");
    fprintf(fid, "\\begin{tabular}{@{}cccccccc@{}}\n\\hline\n");
    fprintf(fid, "\\textbf{Scen.} & \\textbf{Controller} & $\\mathbf{R^2}$ \\textbf{[\\%%]} & \\textbf{CTE RMS [m]} & \\textbf{Turn length [m]} & \\textbf{Peak yaw rate [rad/s]} & \\textbf{Dist. to own teacher [m]} & \\textbf{Dist. to other teacher [m]} \\\\\n\\hline\n");
    own   = containers.Map(["Student (Nested)","Student (Terminal)"], ["StudentN-Nested","StudentT-Terminal"]);
    other = containers.Map(["Student (Nested)","Student (Terminal)"], ["StudentN-Terminal","StudentT-Nested"]);
    for k = 1:height(CL)
        c = CL.controller(k); p = PD(PD.scenario == CL.scenario(k), :);
        if isKey(own, c), d1 = sprintf("%.3f", p.(own(c))); d2 = sprintf("%.3f", p.(other(c)));
        else, d1 = "--"; d2 = "--"; end
        fprintf(fid, "%d & %s & %.2f & %.3f & %.2f & %.3f & %s & %s \\\\\n", CL.scenario(k), c, ...
            CL.R2(k), CL.cte_rms(k), CL.align_d(k), CL.w_peak(k), d1, d2);
    end
    fprintf(fid, "\\hline\n\\end{tabular}\n");
    fclose(fid);
end
