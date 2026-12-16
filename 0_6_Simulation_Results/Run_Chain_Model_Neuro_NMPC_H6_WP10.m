%% Run_Chain_Model_Neuro_NMPC_H6_WP10.m  (WP10, 3 Dec 2026)
% Author: Hobbani
% Copy of Run_Chain_Model_Neuro_NMPC.m up to the export of the difference
% figure, with three changes: ctrl_steps_n = 6 (H itself is fixed in the Simulink function),
% the two workspace variables that only _Minimal.m defined, and the heading
% difference wrapped to (-pi, pi]. The old 6-controller part after `keyboard`
% is left out. Output: Table 7 values in the console and Figure_10_H6.png.
% Expected Table 7 (from the saved 12 Apr H = 6 run):
%   dv_l 0.4868/0.0059/0.0361, dv_r 0.6664/0.0069/0.0480,
%   de_p 1.4058/0.1088/0.3323, de_theta 3.1051/0.1431/0.2121 (max/mean|.|/RMSE)
%% MATLAB test state space model for left and right chain

% Clean workspace
clear; close all; clc;

% Plot fontsize
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
Colors          = {'g', 'b', 'm', 'k', 'c',[0.929, 0.694, 0.125]};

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
controllers = {'Pure Pursuit', 'Multi-Goal', 'Sliding Mode', 'Terminal-NMPC', 'Nested-NMPC', 'Neuro-NMPC'};
pred_steps_n        = 12;
ctrl_steps_n        = 6;           % Table 2 (H = 6); the Simulink MATLAB function sets H = 6 directly
Qf_Diag             = [0 0 0 0];   % WP10: defined in _Minimal.m, missing here
iter_num            = 50;          % WP10: defined in _Minimal.m, missing here
pred_steps_t        = 12;
ctrl_steps          = 1;
optim_id            = 1;

%% Waypoints
waypoints           = [0 0; 7 3; 6 6; 14 13; -8 0; -4 0; -3 -7; 0 0];

%% Testrun
sim_results = struct();

for i = 5:6
    % Select control mode
    ctrl_mode = i + 1;
    ctrl_name = controllers{ctrl_mode-1};
    fprintf('Simulation running for %s ... \n', ctrl_name);

    % Run model
    load_system(mdl_name);
    sim(mdl_name, [0 1000]);

    % Store relevant signals
    sim_results(i-4).ctrl_mode   = ctrl_mode;
    sim_results(i-4).ctrl_name   = ctrl_name;
    sim_results(i-4).simtime     = simtime;
    sim_results(i-4).vLeftAct    = v_left_act;
    sim_results(i-4).vRightAct   = v_right_act;
    sim_results(i-4).e_P         = e_p;
    sim_results(i-4).e_Theta     = e_theta;
    sim_results(i-4).x_pos       = x_pos;
    sim_results(i-4).y_pos       = y_pos;
    sim_results(i-4).goal_check  = goal_check;
    sim_results(i-4).dist        = dist;

    % Also keep NN raw outputs if Neuro controller
    if ctrl_mode == 7
        sim_results(i-4).v_left_nn  = v_left_nn;
        sim_results(i-4).v_right_nn = v_right_nn;
    end

    fprintf('Driven Dist.: %.2f m \n', dist(end));

    % Existing per-run plots
    figure(); set(gcf,"Position",[100 100 900 900]);
    subplot(121);
    plot(waypoints(:,1), waypoints(:,2), 'r.', 'MarkerSize',40); hold on;
    plot(x_pos, y_pos, 'Color', Colors{ctrl_mode-1}, 'LineWidth', 2);
    xlabel('X Position [m]', 'FontSize', label_fntsz);
    ylabel('Y Position [m]', 'FontSize', label_fntsz); grid minor;
    title('Trajectory Tracking Controllers', 'FontSize', title_fntsz);
    set(gca, 'FontSize', ticks_fntsz);

    subplot(122);
    plot(simtime, goal_check, '-b', 'LineWidth', 2);
    xlabel('Time [s]', 'FontSize', label_fntsz);
    ylabel('Goal Reached [-]', 'FontSize', label_fntsz); grid minor;
    title('Check Goal Check', 'FontSize', title_fntsz);
    set(gca, 'FontSize', ticks_fntsz);

    if ctrl_mode == 7
        sat_lim = 0.4;
        sat_color = [1.00 0.45 0.45];
        y_limits = [-0.5 0.5];

        %% LEFT NN OUTPUT
        figure(13); set(gcf,"Position",[100 100 2800 1000]);
        subplot(121); hold on;

        sat_idx_left = abs(v_left_nn) > sat_lim;
        sat_regions = bwconncomp(sat_idx_left);

        patch_handle = [];

        for k = 1:sat_regions.NumObjects
            idx = sat_regions.PixelIdxList{k};

            h = patch([simtime(idx(1)) simtime(idx(end)) simtime(idx(end)) simtime(idx(1))], ...
                      [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                      sat_color, ...
                      'EdgeColor','none', ...
                      'FaceAlpha',0.35);

            if isempty(patch_handle)
                patch_handle = h;
            end
        end

        p1 = plot(simtime, v_left_nn,'-b','LineWidth',2);
        p2 = plot(simtime, sat_lim*ones(size(simtime)),'-r','LineWidth',2);
        p3 = plot(simtime,-sat_lim*ones(size(simtime)),'-g','LineWidth',2);

        xlabel('Time [s]','FontSize',label_fntsz);
        ylabel('NN Left Velocity [m/s]','FontSize',label_fntsz);
        title('Unsaturated Neural Control Input (left track)','FontSize',title_fntsz);

        legend([patch_handle p1 p2 p3], ...
               {'Saturation region','NN output','Upper bound','Lower bound'}, ...
               'Location','south');

        grid minor;
        set(gca,'FontSize',ticks_fntsz);

        %% RIGHT NN OUTPUT
        subplot(122); hold on;

        sat_idx_right = abs(v_right_nn) > sat_lim;
        sat_regions = bwconncomp(sat_idx_right);

        for k = 1:sat_regions.NumObjects
            idx = sat_regions.PixelIdxList{k};
            patch([simtime(idx(1)) simtime(idx(end)) simtime(idx(end)) simtime(idx(1))], ...
                  [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                  sat_color, ...
                  'EdgeColor','none', ...
                  'FaceAlpha',0.35);
        end

        plot(simtime, v_right_nn,'-b','LineWidth',2);
        plot(simtime, sat_lim*ones(size(simtime)),'-r','LineWidth',2);
        plot(simtime,-sat_lim*ones(size(simtime)),'-g','LineWidth',2);

        xlabel('Time [s]','FontSize',label_fntsz);
        ylabel('NN Right Velocity [m/s]','FontSize',label_fntsz);
        title('Unsaturated Neural Control Input (right track)','FontSize',title_fntsz);

        grid minor;
        set(gca,'FontSize',ticks_fntsz);

        exportgraphics(figure(13), 'saturation_measurement_H6.png', 'Resolution', 600);
    end
end

%% Comparison figure: Nested-NMPC vs Neuro-NMPC
% sim_results(1) -> Nested-NMPC
% sim_results(2) -> Neuro-NMPC

nested = sim_results(1);
neuro  = sim_results(2);

% Compute difference signals
dvLeft   = neuro.vLeftAct  - nested.vLeftAct;
dvRight  = neuro.vRightAct - nested.vRightAct;
deP      = neuro.e_P       - nested.e_P;
deTheta  = neuro.e_Theta   - nested.e_Theta;
deTheta  = atan2(sin(deTheta), cos(deTheta));   % WP10: wrap the difference to (-pi, pi]

% Compute statistics
stats = struct();

stats.vLeft.max   = max(abs(dvLeft));
stats.vLeft.mean  = mean(abs(dvLeft));
stats.vLeft.rmse  = sqrt(mean(dvLeft.^2));

stats.vRight.max  = max(abs(dvRight));
stats.vRight.mean = mean(abs(dvRight));
stats.vRight.rmse = sqrt(mean(dvRight.^2));

stats.eP.max      = max(abs(deP));
stats.eP.mean     = mean(abs(deP));
stats.eP.rmse     = sqrt(mean(deP.^2));

stats.eTheta.max  = max(abs(deTheta));
stats.eTheta.mean = mean(abs(deTheta));
stats.eTheta.rmse = sqrt(mean(deTheta.^2));

% Print statistics to console
fprintf('\nDifference statistics (Neuro − Nested)\n');
fprintf('--------------------------------------\n');
fprintf('ΔvLeft   : max = %.4f | mean = %.4f | RMSE = %.4f\n', ...
    stats.vLeft.max, stats.vLeft.mean, stats.vLeft.rmse);

fprintf('ΔvRight  : max = %.4f | mean = %.4f | RMSE = %.4f\n', ...
    stats.vRight.max, stats.vRight.mean, stats.vRight.rmse);

fprintf('Δe_P     : max = %.4f | mean = %.4f | RMSE = %.4f\n', ...
    stats.eP.max, stats.eP.mean, stats.eP.rmse);

fprintf('Δe_theta : max = %.4f | mean = %.4f | RMSE = %.4f\n\n', ...
    stats.eTheta.max, stats.eTheta.mean, stats.eTheta.rmse);


% Plot difference signals
figure(20); clf;
set(gcf,"Position",[100 100 2800 1000]);

subplot(221); hold on;
plot(nested.simtime, dvLeft, 'k', 'LineWidth', 2);
yline(0,'--r','LineWidth',1.5);
xlabel('Time [s]', 'FontSize', label_fntsz);
ylabel('\Delta v_{Left} [m/s]', 'FontSize', label_fntsz);
title('Difference in Left Track Velocity', 'FontSize', title_fntsz);
grid minor;
set(gca,'FontSize',ticks_fntsz);

subplot(222); hold on;
plot(nested.simtime, dvRight, 'k', 'LineWidth', 2);
yline(0,'--r','LineWidth',1.5);
xlabel('Time [s]', 'FontSize', label_fntsz);
ylabel('\Delta v_{Right} [m/s]', 'FontSize', label_fntsz);
title('Difference in Right Track Velocity', 'FontSize', title_fntsz);
grid minor;
set(gca,'FontSize',ticks_fntsz);

subplot(223); hold on;
plot(nested.simtime, deP, 'k', 'LineWidth', 2);
yline(0,'--r','LineWidth',1.5);
xlabel('Time [s]', 'FontSize', label_fntsz);
ylabel('\Delta e_P [m]', 'FontSize', label_fntsz);
title('Difference in Position Error', 'FontSize', title_fntsz);
grid minor;
set(gca,'FontSize',ticks_fntsz);

subplot(224); hold on;
plot(nested.simtime, deTheta, 'k', 'LineWidth', 2);
yline(0,'--r','LineWidth',1.5);
xlabel('Time [s]', 'FontSize', label_fntsz);
ylabel('\Delta e_\theta [rad]', 'FontSize', label_fntsz);
title('Difference in Heading Error', 'FontSize', title_fntsz);
grid minor;
set(gca,'FontSize',ticks_fntsz);

% Optional export
exportgraphics(figure(20), 'Figure_10_H6.png', 'Resolution', 600);   % WP10: Fig. 10 of the manuscript
