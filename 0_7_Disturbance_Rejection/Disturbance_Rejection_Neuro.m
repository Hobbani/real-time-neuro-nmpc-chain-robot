%% MATLAB test state space model for left and right chain
% Author: Hobbani

% Clean workspace
clear; close all; clc;

% Plot fontsize
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
Colors          = {'r', 'b'};

% Define and load
Kp_l            = 0.093191; % 0.1133;
Ki_l            = 1.8638;   % 2.265;
Kp_r            = 0.074915; % 0.1491;
Ki_r            = 1.4983;   % 1.661;
Ts              = 10;
Ks              = 1;
lookahead_d     = 0.3;
goal_tolerance  = 0.05;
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
mdl_name        = 'Horizon_Plant_Disturbance_Neuro_NMPC';
% mdl_name        = 'Horizon_Plant_NMPC';

%% Closed-Loop State-Space Modeling of Chain Dynamics with PI Controllers
% Display the discrete state-space matrices
A_pi_l              = 1;
B_pi_l              = dT;
C_pi_l              = Ki_l;
D_pi_l              = Kp_l;
A_pi_r              = 1;
B_pi_r              = dT;
C_pi_r              = Ki_r;
D_pi_r              = Kp_r;

% Calculate cloosed loop state space model
A_l_clsd            = [Al-Bl*D_pi_l*Cl Bl*C_pi_l; -B_pi_l*Cl A_pi_l];
B_l_clsd            = [Bl*D_pi_l; B_pi_l];
C_l_clsd            = [Cl 0];
D_l_clsd            = 0;
A_r_clsd            = [Ar-Br*D_pi_r*Cr Br*C_pi_r; -B_pi_r*Cr A_pi_r];
B_r_clsd            = [Br*D_pi_r; B_pi_r];
C_r_clsd            = [Cr 0];
D_r_clsd            = 0;
Qf_Diag             = [0 0 0 0];
iter_num            = 50;

% Controller Names
controllers         = {'Nested-NMPC', 'Neuro-NMPC'};
pred_steps_n        = 12;
ctrl_steps_n        = 6;
pred_steps_t        = 12;
ctrl_steps          = 1;
optim_id            = 1;

% Load mu and sig
load("nested_nmpc_training_norm.mat", "Xmin", "Xmax");

%% Waypoints and Scenario
waypoints           = [0 0; 7 7];
scenario_num        = 3;
t1                  = 15;
t2                  = 20;

%% Simulation Loop

% Storage: rows=scenario, cols=controller (1=T-NMPC, 2=N-NMPC)
Tvec    = cell(scenario_num, 2);
Xtraj   = cell(scenario_num, 2);
Ytraj   = cell(scenario_num, 2);
Thtraj  = cell(scenario_num, 2);
Dist    = cell(scenario_num, 2);

Xref    = cell(scenario_num, 2);  % x_set
Yref    = cell(scenario_num, 2);  % y_set

Mx      = cell(scenario_num, 2);  % metrics for x
My      = cell(scenario_num, 2);  % metrics for y

for j = 1:scenario_num
    for i = 4:5
        scenario_id = j;

        % Some output text
        fprintf('Simulation running for %s and Scenario %i ... \n', controllers{i-3}, scenario_id);

        % Select control mode
        ctrl_mode = i+1;  % 5 -> Nested-NMPC & 6 -> Gaussian-NMPC

        % Run Model (assumes it logs: simtime, x_pos, y_pos, theta_pos, dist, x_set, y_set)
        sim(mdl_name, [0 50]);

        % Map i to controller index: i=4->1 (T-NMPC), i=5->2 (N-NMPC)
        cidx = i - 3;

        % Store signals
        Tvec{j,cidx}   = simtime(:);
        Xtraj{j,cidx}  = x_pos(:);
        Ytraj{j,cidx}  = y_pos(:);
        Thtraj{j,cidx} = theta_pos(:);
        Dist{j,cidx}   = dist(:);

        Xref{j,cidx}   = x_set(:);
        Yref{j,cidx}   = y_set(:);

        % Metrics (per axis)
        % (Your function expects same length vectors)
        Mx{j,cidx} = calculateControllerMetrics(Xref{j,cidx}, Xtraj{j,cidx}, Tvec{j,cidx});
        My{j,cidx} = calculateControllerMetrics(Yref{j,cidx}, Ytraj{j,cidx}, Tvec{j,cidx});
    end
end

%% ===== Combined Metrics Summary (X/Y averaged) =====

fprintf('\n================ Combined Tracking Metrics ================\n');

for j = 1:scenario_num

    fprintf('\nScenario %d:\n', j);

    for c = 1:2   % 1=Nested-NMPC, 2=Gaussian-NMPC

        % Average metrics over X and Y
        RMSE_xy = 0.5 * (Mx{j,c}.RMSE + My{j,c}.RMSE);
        IAE_xy  = 0.5 * (Mx{j,c}.IAE  + My{j,c}.IAE);

        fprintf('  %-7s | RMSE_xy = %.4f , IAE_xy = %.4f\n', ...
            controllers{c}, RMSE_xy, IAE_xy);
    end
end

fprintf('===========================================================\n');

%% ===== Plot: 2x3 subplots (X row, Y row) =====

fig = figure('Color','w');
set(fig, 'Position', [100 100 2800 1000]);

% Scenario titles (edit if you want slightly different wording)
scenario_titles = { ...
    '(i) Slip scaling', ...
    '(ii) Constant velocity bias', ...
    '(iii) Yaw-rate bias', ...
    '(iv) Translational push (hold [0,0])' ...
};

% Disturbance shading
dist_color = [1.0 0.85 0.4];   % soft yellow/orange
dist_alpha = 0.6;

shadeDisturbance = @(ax,t1,t2,ymin,ymax) ...
    patch(ax, ...
        [t1 t2 t2 t1], ...
        [ymin ymin ymax ymax], ...
        dist_color, ...
        'FaceAlpha', dist_alpha, ...
        'EdgeColor','none');

for j = 1:scenario_num

    % Use T-NMPC time vector as base
    t = Tvec{j,1};

    % ---------- Row 1: X ----------
    ax1 = subplot(2, scenario_num, j); hold(ax1,'on'); grid(ax1,'minor');

    % Reference
    pRef = plot(t, Xref{j,1}, 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');

    % T-NMPC / N-NMPC
    pT = plot(t, Xtraj{j,1}, Colors{1}, 'LineWidth', 2.2, 'DisplayName', 'Nested-NMPC');
    pN = plot(t, Xtraj{j,2}, Colors{2}, 'LineWidth', 2.2, 'DisplayName', 'Gaussian-NMPC');

    title(sprintf('%s: x(t)', scenario_titles{j}), 'FontSize', title_fntsz);
    xlabel('Time [s]', 'FontSize', label_fntsz);
    ylabel('x [m]', 'FontSize', label_fntsz);
    set(ax1, 'FontSize', ticks_fntsz); ylim([-0.1 8]);

    % --- Disturbance time window shading ---
    yl = ylim(ax1);
    pDist = shadeDisturbance(ax1, t1, t2, yl(1), yl(2));
    uistack(pDist, 'bottom');  % keep curves visible

    % Metrics text (bottom-right, color-coded)
    txtX_T = sprintf('RMSE = %.3f, IAE = %.3f', ...
                     Mx{j,1}.RMSE, Mx{j,1}.IAE);

    txtX_N = sprintf('RMSE = %.3f, IAE = %.3f', ...
                     Mx{j,2}.RMSE, Mx{j,2}.IAE);

    text(ax1, 0.98, 0.12, txtX_T, ...
        'Units','normalized', ...
        'HorizontalAlignment','right', 'VerticalAlignment','bottom', ...
        'FontSize', legend_fntsz-2, ...
        'Color', pT.Color, ...
        'BackgroundColor','w', 'Margin',4);

    text(ax1, 0.98, 0.02, txtX_N, ...
        'Units','normalized', ...
        'HorizontalAlignment','right', 'VerticalAlignment','bottom', ...
        'FontSize', legend_fntsz-2, ...
        'Color', pN.Color, ...
        'BackgroundColor','w', 'Margin',4);

    % Show legend ONLY in the first subplot (top-left)
    if j == 1
        legend(ax1, [pRef pT pN pDist], ...
            {'Reference','Nested-NMPC','Neuro-NMPC','Disturbance window'}, ...
            'FontSize', legend_fntsz, ...
            'Location','best');
    end


    % ---------- Row 2: Y ----------
    ax2 = subplot(2, scenario_num, scenario_num + j); hold(ax2,'on'); grid(ax2,'minor');

    % Reference
    pRefY = plot(t, Yref{j,1}, 'k--', 'LineWidth', 2, 'DisplayName', 'Reference');

    % T-NMPC / N-NMPC
    pTY = plot(t, Ytraj{j,1}, Colors{1}, 'LineWidth', 2.2, 'DisplayName', 'Nested-NMPC');
    pNY = plot(t, Ytraj{j,2}, Colors{2}, 'LineWidth', 2.2, 'DisplayName', 'Gaussian-NMPC');

    title(sprintf('%s: y(t)', scenario_titles{j}), 'FontSize', title_fntsz);
    xlabel('Time [s]', 'FontSize', label_fntsz);
    ylabel('y [m]', 'FontSize', label_fntsz);
    set(ax2, 'FontSize', ticks_fntsz); ylim([-0.1 8]);

    % --- Disturbance time window shading ---
    yl = ylim(ax2);
    pDistY = shadeDisturbance(ax2, t1, t2, yl(1), yl(2));
    uistack(pDistY, 'bottom');

    % Metrics text (bottom-right, color-coded)
    txtY_T = sprintf('RMSE = %.3f, IAE = %.3f', ...
                     My{j,1}.RMSE, My{j,1}.IAE);

    txtY_N = sprintf('RMSE = %.3f, IAE = %.3f', ...
                     My{j,2}.RMSE, My{j,2}.IAE);

    text(ax2, 0.98, 0.12, txtY_T, ...
        'Units','normalized', ...
        'HorizontalAlignment','right', 'VerticalAlignment','bottom', ...
        'FontSize', legend_fntsz-2, ...
        'Color', pTY.Color, ...
        'BackgroundColor','w', 'Margin',4);

    text(ax2, 0.98, 0.02, txtY_N, ...
        'Units','normalized', ...
        'HorizontalAlignment','right', 'VerticalAlignment','bottom', ...
        'FontSize', legend_fntsz-2, ...
        'Color', pNY.Color, ...
        'BackgroundColor','w', 'Margin',4);

    % No legend here (only first subplot)
end

exportgraphics(fig, 'disturbance_rejection.png', 'Resolution', 600);
