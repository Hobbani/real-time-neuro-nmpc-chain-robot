%% Simulation analysis for nested-neuro-nmpc disturbance rejection
% Author: Hobbani
% Date: 02.04.2026
clear; close all; clc;
load('nested_neuro_nmpc_disturbance_data.mat');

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

% Scenario titles 
scenario_titles = { ...
    '(i) Slip scaling', ...
    '(ii) Constant velocity bias', ...
    '(iii) Yaw-rate bias', ...
    '(iv) Translational push (hold [0,0])' ...
};

% Disturbance shading
dist_color = [1.0 0.85 0.4];  
dist_alpha = 0.6;

shadeDisturbance = @(ax,t1,t2,ymin,ymax) ...
    patch(ax, ...
        [t1 t2 t2 t1], ...
        [ymin ymin ymax ymax], ...
        dist_color, ...
        'FaceAlpha', dist_alpha, ...
        'EdgeColor','none');

for j = 1:scenario_num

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
    uistack(pDist, 'bottom');  

    % Metrics text 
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

    % Show legend 
    if j == 1
        legend(ax1, [pRef pT pN pDist], ...
            {'Reference','Nested-NMPC','Neuro-NMPC','Disturbance window'}, ...
            'FontSize', legend_fntsz, ...
            'Location','northwest');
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

    % Metrics text 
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

end

figName = 'disturbance_results';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);
