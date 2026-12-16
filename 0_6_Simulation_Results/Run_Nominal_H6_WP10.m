%% Run_Nominal_H6_WP10.m  (WP10, 3 Dec 2026)
% Author: Hobbani
% Regenerates the nominal simulation of Sec. 4.2 with the Nested-NMPC teacher
% at control horizon H = 6 (Table 2). Run from 0_6_Simulation_Results in MATLAB
% (interactive, not -batch, so that the figures get their full size).
%   Figure_8_H6.png  -> robotica/figures/Figure_8.png   (trajectories, Table 6)
%   Figure_10_H6.png  -> robotica/figures/Figure_10.png   (Nested - Neuro, Table 7)
% Fig. 9 shows only the network and does not change.
% Expected Table 6 (Terminal / Nested / Neuro): R^2 66.74/68.12/64.68 %,
% RMSE 3.15/3.08/3.24 m, distance 66.72/65.78/66.12 m.

% 1) Three controllers, Table 6 and Fig. 8 (ctrl_steps_n = 6 in _Minimal.m)
run('Run_Chain_Model_Neuro_NMPC_Minimal.m');
exportgraphics(figure(1), 'Figure_8_H6.png', 'Resolution', 600);
disp(metrics_tbl);
fprintf('Driven distance: %.2f / %.2f / %.2f m\n', Distance(end,1), Distance(end,2), Distance(end,3));

% 2) Nested vs. Neuro, Table 7 and Fig. 10 (heading difference wrapped)
run('Run_Chain_Model_Neuro_NMPC_H6_WP10.m');
