%% Simulation analysis for  nested-neuro-nmpc against nested and terminal nmpc
% Author: Hobbani
% Date: 01.04.2026
clear; close all; clc;
load('nested_terminal_neuro_nmpc_simulation_data.mat');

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

nWp = size(waypoints,1) - 1;
for k = 1:nWp
    xk = waypoints(k,1);
    yk = waypoints(k,2);
    if k < nWp
        dirVec = waypoints(k+1,:) - waypoints(k,:);
    else
        dirVec = waypoints(k,:) - waypoints(k-1,:);
    end
    if norm(dirVec) < eps
        dirVec = [1 0];
    else
        dirVec = dirVec / norm(dirVec);
    end
    perpVec = [-dirVec(1) dirVec(2)];
    offset = 1;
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

zoom_center_x   = [14 6];
zoom_center_y   = [13 6];
zoom_width_x    = [0.3 0.3];               
zoom_width_y    = [0.3 0.3];              
pos(1,:)        = [0.16, 0.75, 0.15, 0.15]; 
pos(2,:)        = [0.30, 0.16, 0.15, 0.15];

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

zoom_axes(2) = axes('Position', pos(2,:)); box on; hold on;
for i = 1:3
    plot(X_Pos(:,i), Y_Pos(:,i), 'Color', Colors{i}, 'LineWidth', 2);
end
plot(zoom_center_x(2), zoom_center_y(2), 'r.', 'MarkerSize', 40);  grid minor;
xlim([zoom_center_x(2) - zoom_width_x(2)/2, zoom_center_x(2) + zoom_width_x(2)/2]);
ylim([zoom_center_y(2) - zoom_width_y(2)/2, zoom_center_y(2) + zoom_width_y(2)/2]);
set(zoom_axes(2), 'FontSize', ticks_fntsz);
title(sprintf('Zoom: x = %.f y = %.f',zoom_center_x(2), zoom_center_y(2)), 'FontSize', title_fntsz-2);

zoom_center_xt   = [200 505];
zoom_center_yt   = [7 -0.6];
zoom_width_xt    = [20 20];            
zoom_width_yt    = [2 3];             
post(1,:)        = [0.60, 0.61, 0.1, 0.1]; 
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

figName = 'simulation_results';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);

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

metrics         = [struct2array(metrics_mpc); struct2array(metrics_nmpc); struct2array(metrics_nnmpc)];
metrics_tbl     = array2table(metrics, 'VariableNames', fieldnames(metrics_mpc), 'RowNames', strcat(controllers));

figure('Name', 'Controller Performance Metrics', 'NumberTitle', 'off', 'Position', [100, 100, 700, 400]);
uitable('Data', table2cell(metrics_tbl), ...
        'ColumnName', metrics_tbl.Properties.VariableNames, ...
        'RowName', metrics_tbl.Properties.RowNames, ...
        'Position', [20, 20, 660, 360], ...
        'FontSize', 10);

figName = 'simulation_results_table';
savefig(gcf, [figName,'.fig']);