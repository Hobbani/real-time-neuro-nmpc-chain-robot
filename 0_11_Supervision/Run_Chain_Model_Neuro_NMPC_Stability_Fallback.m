%% MATLAB test state space model for left and right chain
% Author: Hobbani

%   Neuro with segmenter + fallback   vs   Neuro without segmenter + with fallback
%   Neuro with segmenter + fallback   vs   Neuro without segmenter + without fallback
%   Neuro with segmenter + fallback   vs   Neuro with segmenter + without fallback

clear; close all; clc;

%% Plot settings
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;

%% Define and load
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
load("nested_nmpc_training_norm.mat", "Xmin", "Xmax");

%% Closed-loop state-space modeling of chain dynamics with PI controllers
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

%% Controller names
controllers         = {'Pure Pursuit', 'Multi-Goal', 'Sliding Mode', ...
                       'Terminal-NMPC', 'Nested-NMPC', 'Neuro-NMPC'};

pred_steps_n        = 12;
ctrl_steps_n        = 6;
pred_steps_t        = 12;
ctrl_steps          = 1;
optim_id            = 1;

%% Scenario 2 only
waypoints_0         = [0 0; 10 22; 22 22; 28 10; 32 -6; 18 -12; 5 -8];
waypoints_1         = [0 0; -10 -10; 30 -10; 30 30; -10 30; 0 0; 0 0];
waypoints           = waypoints_1;
scenario_id         = 1;                 % second scenario in the model logic
Qf_Diag             = [0 0 0 0];
iter_num            = 50;
sim_stop_time       = [520 520 720 520];
ctrl_mode           = 7;                 % Neuro-NMPC only

%% Comparison case names
baseline_name       = 'Reference: Neuro with waypoint segmenter and fallback';
scenario_names      = {'Scenario 2: Neuro without waypoint segmenter and with fallback', ...
                       'Scenario 2: Neuro without waypoint segmenter and fallback', ...
                       'Scenario 2: Neuro with waypoint segmenter and without fallback'};

%% Cases to simulate
% Case 1 = reference
% Case 2 = no segmenter, fallback on
% Case 3 = no segmenter, fallback off
% Case 4 = segmenter on, fallback off
cases(1).name           = baseline_name;
cases(1).do_segmenter   = 1;
cases(1).do_fallback    = 1;

cases(2).name           = scenario_names{1};
cases(2).do_segmenter   = 0;
cases(2).do_fallback    = 1;

cases(3).name           = scenario_names{2};
cases(3).do_segmenter   = 0;
cases(3).do_fallback    = 0;

cases(4).name           = scenario_names{3};
cases(4).do_segmenter   = 1;
cases(4).do_fallback    = 0;

theta_tol           = 0.1;
%% Preallocate results
sim_results = struct();

%% Run simulations
fprintf('\n====================================================\n');
fprintf('Running reviewer-2 figure simulations for Scenario 2\n');
fprintf('====================================================\n');

for c = 1:numel(cases)

    fprintf('\nRunning case: %s\n', cases(c).name);

    do_segmenter = cases(c).do_segmenter; %#ok<NASGU>
    do_fallback  = cases(c).do_fallback;  %#ok<NASGU>

    assignin('base', 'scenario_id',   scenario_id);
    assignin('base', 'waypoints',     waypoints);
    assignin('base', 'ctrl_mode',     ctrl_mode);
    assignin('base', 'do_segmenter',  do_segmenter);
    assignin('base', 'do_fallback',   do_fallback);

    load_system(mdl_name);
    sim(mdl_name, [0 sim_stop_time(c)]);

    sim_results(c).name            = cases(c).name;
    sim_results(c).do_segmenter    = cases(c).do_segmenter;
    sim_results(c).do_fallback     = cases(c).do_fallback;
    sim_results(c).simtime         = simtime(:);
    sim_results(c).x_pos           = x_pos(:);
    sim_results(c).y_pos           = y_pos(:);
    sim_results(c).x_set           = x_set(:);
    sim_results(c).y_set           = y_set(:);
    sim_results(c).v_left_set      = v_left_set(:);
    sim_results(c).v_right_set     = v_right_set(:);
    sim_results(c).v_left_nn       = v_left_nn(:);
    sim_results(c).v_right_nn      = v_right_nn(:);
    sim_results(c).v_left_nn_fb    = v_left_nn_fb(:);
    sim_results(c).v_right_nn_fb   = v_right_nn_fb(:);
    sim_results(c).nn_fb_active    = nn_fb_active(:);
    sim_results(c).goal_check      = goal_check(:);
    sim_results(c).dist            = dist(:);

    % Metrics
    metrics_x = calculateControllerMetrics(sim_results(c).x_set, sim_results(c).x_pos, sim_results(c).simtime);
    metrics_y = calculateControllerMetrics(sim_results(c).y_set, sim_results(c).y_pos, sim_results(c).simtime);
    metrics_o = calculateOverallMetrics(metrics_x, metrics_y);

    sim_results(c).metrics_x = metrics_x;
    sim_results(c).metrics_y = metrics_y;
    sim_results(c).metrics   = metrics_o;
end

%% Figure
figure(30); clf;
set(gcf, 'Position', [50 50 3600 1200]);

% Colors
col_ref         = [0 0 1];              % blue
col_cmp         = [0 0 0];              % black
col_box         = [0.6 0.6 0.6];        % gray fill
col_wp_base     = [1 0 0];              % red
col_start       = [0 0.8 0];            % green
col_fb_ref      = [0.55 0.75 1.00];     % light blue
col_fb_cmp      = [1.00 0.70 0.70];     % light red

y_limits        = [-0.5 0.5];

% Baseline
ref = sim_results(1);

% Comparisons:
% column 1 -> case 2
% column 2 -> case 3
% column 3 -> case 4
cmp_indices = [2 3 4];

for col = 1:3

    cmp = sim_results(cmp_indices(col));

    % Metric strings
    ref_leg_str = sprintf('Neuro (segmenter on, fallback on) \n R^2 = %.2f %% , RMSE = %.2f m', ...
        ref.metrics.R_squared, ref.metrics.RMSE);

    if cmp.do_segmenter == 0 && cmp.do_fallback == 1
        cmp_leg_str = sprintf('Neuro (segmenter off, fallback on) \n R^2 = %.2f %% , RMSE = %.2f m', ...
            cmp.metrics.R_squared, cmp.metrics.RMSE);
    elseif cmp.do_segmenter == 0 && cmp.do_fallback == 0
        cmp_leg_str = sprintf('Neuro (segmenter off, fallback off) \n R^2 = %.2f %% , RMSE = %.2f m', ...
            cmp.metrics.R_squared, cmp.metrics.RMSE);
    elseif cmp.do_segmenter == 1 && cmp.do_fallback == 0
        cmp_leg_str = sprintf('Neuro (segmenter on, fallback off) \n R^2 = %.2f %% , RMSE = %.2f m', ...
            cmp.metrics.R_squared, cmp.metrics.RMSE);
    else
        cmp_leg_str = sprintf('Neuro comparison \n R^2 = %.2f %% , RMSE = %.2f m', ...
            cmp.metrics.R_squared, cmp.metrics.RMSE);
    end

    % ============================================================
    % Row 1: trajectories
    % ============================================================
    subplot(2,3,col); hold on; grid minor; axis equal;

    % Training region [0,20]x[0,20]
    h_box = patch([0 20 20 0], [0 0 20 20], col_box, ...
        'EdgeColor', col_box, ...
        'LineStyle', '--', ...
        'LineWidth', 1.5, ...
        'FaceAlpha', 0.18);

    % Base waypoints
    h_wp = plot(waypoints(:,1), waypoints(:,2), 'o', ...
        'Color', col_wp_base, ...
        'MarkerFaceColor', col_wp_base, ...
        'MarkerSize', 8);

    % Start
    h_start = plot(waypoints(1,1), waypoints(1,2), 's', ...
        'Color', [0 0.5 0], ...
        'MarkerFaceColor', col_start, ...
        'MarkerSize', 8);

    % Reference trajectory
    h_ref = plot(ref.x_pos, ref.y_pos, '-', ...
        'Color', col_ref, 'LineWidth', 2.3);

    % Comparison trajectory
    h_cmp = plot(cmp.x_pos, cmp.y_pos, '-', ...
        'Color', col_cmp, 'LineWidth', 2.3);

    xlabel('X [m]', 'FontSize', label_fntsz);
    ylabel('Y [m]', 'FontSize', label_fntsz);
    title(cmp.name, 'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);

    if col == 1
        legend([h_box, h_ref, h_cmp, h_wp, h_start], ...
            {'Training data region [0,20]x[0,20]', ref_leg_str, cmp_leg_str, ...
             'Base waypoints', 'Start'}, ...
            'FontSize', legend_fntsz-2, 'Location', 'best');
    else
        legend([h_ref, h_cmp], ...
            {ref_leg_str, cmp_leg_str}, ...
            'FontSize', legend_fntsz-2, 'Location', 'best');
    end

    % ============================================================
    % Row 2: fallback outputs + fallback activation regions
    % ============================================================
    subplot(2,3,col+3); hold on; grid minor;

    t_ref   = ref.simtime;
    t_cmp   = cmp.simtime;

    % Reference fallback-active regions
    fb_ref_idx = ref.nn_fb_active(:) > 0.5;
    fb_ref_regions = bwconncomp(fb_ref_idx);
    h_fb_ref_patch = [];

    if col == 4
        for k = 1:fb_ref_regions.NumObjects
            idx = fb_ref_regions.PixelIdxList{k};
            htmp = patch([t_ref(idx(1)) t_ref(idx(end)) t_ref(idx(end)) t_ref(idx(1))], ...
                         [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                         col_fb_ref, ...
                         'EdgeColor', 'none', ...
                         'FaceAlpha', 0.30);
            if isempty(h_fb_ref_patch)
                h_fb_ref_patch = htmp;
            end
        end
    end

    % Comparison fallback-active regions
    fb_cmp_idx = cmp.nn_fb_active(:) > 0.5;
    fb_cmp_regions = bwconncomp(fb_cmp_idx);
    h_fb_cmp_patch = [];

    if col == 1
        for k = 1:fb_cmp_regions.NumObjects
            idx = fb_cmp_regions.PixelIdxList{k};
            htmp = patch([t_cmp(idx(1)) t_cmp(idx(end)) t_cmp(idx(end)) t_cmp(idx(1))], ...
                         [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                         col_fb_cmp, ...
                         'EdgeColor', 'none', ...
                         'FaceAlpha', 0.80);
            if isempty(h_fb_cmp_patch)
                h_fb_cmp_patch = htmp;
            end
        end
    end

    % Bounds
    h_vmax1 = yline(v_max,  '--r', 'LineWidth', 2.0);
    h_vmax2 = yline(-v_max, '--g', 'LineWidth', 2.0);

    % Comparison commands after fallback supervisor
    h_cmp_l = plot(t_cmp, cmp.v_left_nn_fb,  '-',  'Color', col_cmp, 'LineWidth', 1.8);
    h_cmp_r = plot(t_cmp, cmp.v_right_nn_fb, '--', 'Color', [0 0 1], 'LineWidth', 1.8);

    xlabel('t [s]', 'FontSize', label_fntsz);
    ylabel('Commanded velocity [m/s]', 'FontSize', label_fntsz);
    title(strrep(cmp.name, 'Scenario 2: ', ''), ...
        'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);
    ylim(y_limits);
    xlim([0 sim_stop_time(cmp_indices(col))]);

    if col == 1
        % First bottom subplot keeps legend
        legend_handles = [];
        legend_labels  = {};

        if ~isempty(h_fb_ref_patch)
            legend_handles = [legend_handles, h_fb_ref_patch];
            legend_labels  = [legend_labels, {'Fallback active: reference'}];
        end
        if ~isempty(h_fb_cmp_patch)
            legend_handles = [legend_handles, h_fb_cmp_patch];
            legend_labels  = [legend_labels, {'Fallback active'}];
        end

        legend_handles = [legend_handles, h_vmax1, h_vmax2, h_cmp_l, h_cmp_r];
        legend_labels  = [legend_labels, ...
            {'v_{max}', 'v_{min}', ...
             'Bounded Neuro u_{left}', 'Bounded Neuro u_{right}'}];

        legend(legend_handles, legend_labels, ...
            'FontSize', legend_fntsz-2, 'Location', 'best');
    else
        legend off;
    end

    fb_idx = cmp.nn_fb_active(:) > 0.5;
    fb_regions = bwconncomp(fb_idx);

    fb_ratio = 100*mean(fb_idx);
    num_fb_regions = fb_regions.NumObjects;

    max_fb_dur = 0;
    for kk = 1:fb_regions.NumObjects
        idx = fb_regions.PixelIdxList{kk};
        dur = t_cmp(idx(end)) - t_cmp(idx(1));
        if dur > max_fb_dur
            max_fb_dur = dur;
        end
    end

    final_goal_error = cmp.dist(end);
    mission_ok = cmp.goal_check(end) > 0.5;

    if col == 1
        txt = sprintf(['Fallback ratio: %.1f %%\n' ...
                       'Episodes: %d\n' ...
                       'Longest episode: %.1f s'], ...
                       fb_ratio, num_fb_regions, max_fb_dur);

        text(0.65, 0.02, txt, ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'left', ...
        'VerticalAlignment', 'bottom', ...
        'BackgroundColor', 'w', ...
        'EdgeColor', [0.6 0.6 0.6], ...
        'Margin', 6, ...
        'FontSize', 16);
    else
        txt = sprintf(['Expected values:\n' ...
                    'Fallback ratio: %.1f %%\n' ...
                   'Episodes: %d\n' ...
                   'Longest episode: %.1f s'], ...
                   fb_ratio, num_fb_regions, max_fb_dur);

        text(0.65, 0.02, txt, ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'left', ...
        'VerticalAlignment', 'bottom', ...
        'BackgroundColor', 'w', ...
        'EdgeColor', [0.6 0.6 0.6], ...
        'Margin', 6, ...
        'FontSize', 16);
    end

end

exportgraphics(figure(30), 'fallback_simulation.png', 'Resolution', 600);

%% Command window summary
fprintf('\n\n==================== SUMMARY ====================\n');
for c = 1:numel(sim_results)
    fprintf('\n%s\n', sim_results(c).name);
    fprintf('  Segmenter: %d | Fallback: %d\n', sim_results(c).do_segmenter, sim_results(c).do_fallback);
    fprintf('  Final position: [%.3f, %.3f]\n', sim_results(c).x_pos(end), sim_results(c).y_pos(end));
    fprintf('  Overall metrics: R^2 = %.2f %% , RMSE = %.2f m\n', ...
        sim_results(c).metrics.R_squared, sim_results(c).metrics.RMSE);
    fprintf('  v_left_nn_fb range : [%.3f, %.3f]\n', ...
        min(sim_results(c).v_left_nn_fb), max(sim_results(c).v_left_nn_fb));
    fprintf('  v_right_nn_fb range: [%.3f, %.3f]\n', ...
        min(sim_results(c).v_right_nn_fb), max(sim_results(c).v_right_nn_fb));
    fprintf('  Fallback active samples: %d / %d\n', ...
        sum(sim_results(c).nn_fb_active > 0.5), numel(sim_results(c).nn_fb_active));
end
fprintf('=================================================\n');
