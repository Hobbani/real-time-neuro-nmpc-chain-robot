%% MATLAB test state space model for left and right chain
% Author: Hobbani

% Clean workspace
clear; close all; clc;

% Plot fontsize
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
Colors          = {'g', 'b', 'k'};

% Define and load
Kp_l            = 0.093191; % 0.1133;
Ki_l            = 1.8638;   % 2.265;
Kp_r            = 0.074915; % 0.1491;
Ki_r            = 1.4983;   % 1.661;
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
mdl_name        = 'Horizon_Plant_Neuro_NMPC';

% Load mu and sig
load("nested_nmpc_training_norm.mat", "Xmin", "Xmax");

% Control mode (1 = no controller;
%               2 = Pure Pursuit;
%               3 = Multi-Goal Point Stabilization
%               4 = Sliding mode control
%               5 = Terminal-NMPC;
%               6 = Nested-NMPC;
%               7 = Neuro-NMPC;
% ctrl_mode       = 7;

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

% Controller Names
controllers         = {'Terminal-NMPC', 'Nested-NMPC', 'Neuro-NMPC'};
pred_steps_n        = 12;
ctrl_steps_n        = 6;
pred_steps_t        = 12;
ctrl_steps          = 1;
optim_id            = 1;
Qf_Diag             = [0 0 0 0];
iter_num            = 50;

%% Waypoints
waypoints           = [0 0; 7 3; 6 6; 14 13; -8 0; -4 0; -3 -7; 0 0];

%% Simulation Loop

X_Pos               = [];
Y_Pos               = [];
Theta_Pos           = [];
Distance            = [];

% Loop
for i =4:6

    % Some output text
    fprintf('Simulation running for %s ... \n', controllers{i-3});

    % Select control mode
    ctrl_mode       = i+1;

    % Run Model
    load_system(mdl_name);
    sim(mdl_name, [0 1000]);

    % Save data
    X_Pos               = [X_Pos x_pos];
    Y_Pos               = [Y_Pos y_pos];
    Theta_Pos           = [Theta_Pos theta_pos];
    Distance            = [Distance dist];

end

%% Plot

Legend  = {'Waypoints', sprintf('Terminal-NMPC: Driven Dist.: %.2f m',Distance(end,1)), ...
                        sprintf('Nested-NMPC: Driven Dist.: %.2f m',Distance(end,2)), ...
                        sprintf('Neuro-NMPC: Driven Dist.: %.2f m',Distance(end,3))};
Legendx = {'Target X', 'Terminal-NMPC', 'Nested-NMPC', 'Neuro-NMPC'};
Legendy = {'Target Y', 'Terminal-NMPC', 'Nested-NMPC', 'Neuro-NMPC'};

% Plots
figure(1); set(gcf,"Position",[100 100 2600 1200]);
ax(1) = subplot(2,2,[1 3]);
plot(waypoints(:,1), waypoints(:,2), 'r.', 'MarkerSize',40); hold on;

% Label waypoints (exclude the last waypoint)
nWp = size(waypoints,1) - 1;
for k = 1:nWp
    xk = waypoints(k,1);
    yk = waypoints(k,2);

    % Use local path direction to place the label nicely
    if k < nWp
        dirVec = waypoints(k+1,:) - waypoints(k,:);
    else
        dirVec = waypoints(k,:) - waypoints(k-1,:);
    end

    % Normalize direction vector
    if norm(dirVec) < eps
        dirVec = [1 0];
    else
        dirVec = dirVec / norm(dirVec);
    end

    % Perpendicular offset for better visibility
    perpVec = [-dirVec(1) dirVec(2)];

    % Label offset magnitude
    offset = 1;

    % Final label position
    xt = xk + offset * perpVec(1);
    yt = yk + offset * perpVec(2);

    text(xt, yt, sprintf('%d', k), ...
        'FontSize', 16, ...
        'FontWeight', 'bold', ...
        'Color', 'k', ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'middle');
end

for i = 1:3
    plot(X_Pos(:,i), Y_Pos(:,i), 'Color', Colors{i}, 'LineWidth', 2);
end
xlabel('X Position [m]', 'FontSize', label_fntsz);
ylabel('Y Position [m]', 'FontSize', label_fntsz); grid minor;
title('Trajectory Tracking Controllers', 'FontSize', title_fntsz);
set(ax(1), 'FontSize', ticks_fntsz);

% Define zoom plot parameters
zoom_center_x   = [14 6];
zoom_center_y   = [13 6];
zoom_width_x    = [0.3 0.3];                % Width of the x-axis in the zoom plot
zoom_width_y    = [0.3 0.3];                % Width of the y-axis in the zoom plot
pos(1,:)        = [0.16, 0.75, 0.15, 0.15]; % Position of the zoom plot
pos(2,:)        = [0.30, 0.16, 0.15, 0.15];

% Create zoom plot 1
rectangle('Position', [zoom_center_x(1)-0.5, zoom_center_y(1)-0.5, 1, 1], 'EdgeColor', 'k', 'LineWidth', 1.5);
rectangle('Position', [zoom_center_x(2)-0.5, zoom_center_y(2)-0.5, 1, 1], 'EdgeColor', 'k', 'LineWidth', 1.5);
zoom_axes(1) = axes('Position', pos(1,:)); box on; hold on;
for i = 1:3
    plot(X_Pos(:,i), Y_Pos(:,i), 'Color', Colors{i}, 'LineWidth', 2);
end
plot(zoom_center_x(1), zoom_center_y(1), 'r.', 'MarkerSize', 40);  grid minor;
xlim([zoom_center_x(1) - zoom_width_x(1)/2, zoom_center_x(1) + zoom_width_x(1)/2]);
ylim([zoom_center_y(1) - zoom_width_y(1)/2, zoom_center_y(1) + zoom_width_y(1)/2]);
set(zoom_axes(1), 'FontSize', ticks_fntsz);
title(sprintf('Zoom: x = %.f y = %.f',zoom_center_x(1), zoom_center_y(1)), 'FontSize', title_fntsz-2);

% Create zoom plot 2
zoom_axes(2) = axes('Position', pos(2,:)); box on; hold on;
for i = 1:3
    plot(X_Pos(:,i), Y_Pos(:,i), 'Color', Colors{i}, 'LineWidth', 2);
end
plot(zoom_center_x(2), zoom_center_y(2), 'r.', 'MarkerSize', 40);  grid minor;
xlim([zoom_center_x(2) - zoom_width_x(2)/2, zoom_center_x(2) + zoom_width_x(2)/2]);
ylim([zoom_center_y(2) - zoom_width_y(2)/2, zoom_center_y(2) + zoom_width_y(2)/2]);
set(zoom_axes(2), 'FontSize', ticks_fntsz);
title(sprintf('Zoom: x = %.f y = %.f',zoom_center_x(2), zoom_center_y(2)), 'FontSize', title_fntsz-2);

% Define zoom plot parameters
zoom_center_xt   = [200 505];
zoom_center_yt   = [7 -0.6];
zoom_width_xt    = [20 20];                % Width of the x-axis in the zoom plot
zoom_width_yt    = [2 3];                % Width of the y-axis in the zoom plot
post(1,:)        = [0.60, 0.61, 0.1, 0.1]; % Position of the zoom plot
post(2,:)        = [0.62, 0.16, 0.1, 0.1];

ax(2) = subplot(2,2,2);
plot(simtime, x_set, 'r', 'LineWidth',2); grid minor; hold on;
plot(simtime, X_Pos(:,1), 'Color', Colors{1}, 'LineWidth',2);
plot(simtime, X_Pos(:,2), 'Color', Colors{2}, 'LineWidth',2);
plot(simtime, X_Pos(:,3), 'Color', Colors{3}, 'LineWidth',2); hold off;
title('X Position Tracking', 'FontSize', title_fntsz); hold off;
xlabel('Time [s]', 'FontSize', label_fntsz);
ylabel('X Position [m]', 'FontSize', label_fntsz);
set(ax(2), 'FontSize', ticks_fntsz);

% Create zoom plot 1
rectangle('Position', [zoom_center_xt(1)-10, zoom_center_yt(1)-1, 30, 2], 'EdgeColor', 'k', 'LineWidth', 1.5);

zoomt_axes(1) = axes('Position', post(1,:)); box on; hold on;
plot(simtime, x_set, 'r', 'LineWidth',2); grid minor;
for i = 1:3
    plot(simtime, X_Pos(:,i), 'Color', Colors{i}, 'LineWidth', 2);
end

xlim([zoom_center_xt(1) - zoom_width_xt(1)/2, zoom_center_xt(1) + zoom_width_xt(1)/2]);
ylim([zoom_center_yt(1) - zoom_width_yt(1)/2, zoom_center_yt(1) + zoom_width_yt(1)/2]);
hold off; set(zoomt_axes(1), 'FontSize', ticks_fntsz);
title(sprintf('Zoom: t = %.f x = %.f',zoom_center_xt(1), zoom_center_yt(1)), 'FontSize', title_fntsz-2);

ax(3) = subplot(2,2,4);
plot(simtime, y_set, 'r', 'LineWidth',2); grid minor;hold on;
plot(simtime, Y_Pos(:,1), 'Color', Colors{1}, 'LineWidth',2);
plot(simtime, Y_Pos(:,2), 'Color', Colors{2}, 'LineWidth',2);
plot(simtime, Y_Pos(:,3), 'Color', Colors{3}, 'LineWidth',2); hold off;
title('Y Position Tracking', 'FontSize', title_fntsz); hold off;
xlabel('Time [s]', 'FontSize', label_fntsz);
ylabel('Y Position [m]', 'FontSize', label_fntsz);
set(ax(3), 'FontSize', ticks_fntsz);

% Create zoom plot 1
rectangle('Position', [zoom_center_xt(2)-10, zoom_center_yt(2)-1, 30, 2], 'EdgeColor', 'k', 'LineWidth', 1.5);

zoomt_axes(2) = axes('Position', post(2,:)); box on; hold on;
plot(simtime, y_set, 'r', 'LineWidth',2); grid minor;
for i = 1:3
    plot(simtime, Y_Pos(:,i), 'Color', Colors{i}, 'LineWidth', 2);
end

xlim([zoom_center_xt(2) - zoom_width_xt(2)/2, zoom_center_xt(2) + zoom_width_xt(2)/2]);
ylim([zoom_center_yt(2) - zoom_width_yt(2)/2, zoom_center_yt(2) + zoom_width_yt(2)/2]);
set(zoomt_axes(2), 'FontSize', ticks_fntsz);
title(sprintf('Zoom: t = %.f y = %.f',zoom_center_xt(2)-5, zoom_center_yt(2)+1), 'FontSize', title_fntsz-2);

legend(ax(1), Legend, 'Location', 'best', 'FontSize', legend_fntsz);
legend(ax(2), Legendx, 'Location', 'best', 'FontSize', legend_fntsz);
legend(ax(3), Legendy, 'Location', 'best', 'FontSize', legend_fntsz);
% exportgraphics(figure(1), 'simulation_results.png', 'Resolution', 600);

%% Calculate the metrics to assess controller performance
metrics_x_mpc   = calculateControllerMetrics(x_set, X_Pos(:,1), simtime);
metrics_x_nmpc  = calculateControllerMetrics(x_set, X_Pos(:,2), simtime);
metrics_x_nnmpc = calculateControllerMetrics(x_set, X_Pos(:,3), simtime);

metrics_y_mpc   = calculateControllerMetrics(y_set, Y_Pos(:,1), simtime);
metrics_y_nmpc  = calculateControllerMetrics(y_set, Y_Pos(:,2), simtime);
metrics_y_nnmpc = calculateControllerMetrics(y_set, Y_Pos(:,3), simtime);

% Calculate overall metrics --- 23.06.2025
metrics_mpc     = calculateOverallMetrics(metrics_x_mpc, metrics_y_mpc);
metrics_nmpc    = calculateOverallMetrics(metrics_x_nmpc, metrics_y_nmpc);
metrics_nnmpc   = calculateOverallMetrics(metrics_x_nnmpc, metrics_y_nnmpc);

% Metrics
metrics         = [struct2array(metrics_mpc); struct2array(metrics_nmpc); struct2array(metrics_nnmpc)];
metrics_tbl     = array2table(metrics, 'VariableNames', fieldnames(metrics_mpc), 'RowNames', strcat(controllers));

% Create a figure for the table display
figure('Name', 'Controller Performance Metrics', 'NumberTitle', 'off', 'Position', [100, 100, 700, 400]);
uitable('Data', table2cell(metrics_tbl), ...
        'ColumnName', metrics_tbl.Properties.VariableNames, ...
        'RowName', metrics_tbl.Properties.RowNames, ...
        'Position', [20, 20, 660, 360], ...
        'FontSize', 10);
