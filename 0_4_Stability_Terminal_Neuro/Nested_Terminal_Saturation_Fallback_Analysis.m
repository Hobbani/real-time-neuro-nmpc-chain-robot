%% Saturation analysis for nested-neuro-nmpc and terminal-neuro-nmpc
% Author: Hobbani
% Date: 01.04.2026

clear; close all; clc;
load('nested_terminal_neuro_nmpc_saturation_fallback_data.mat');

%% Plot first two rows of the final 3x2 figure
figure(20); clf;
set(gcf, 'Position', [50 50 2500 1200]);

% Colors
col_nested      = [0 0 1];      
col_neuro       = [0 0 0];        
col_neuro_t     = [0 1 0]; 
col_box         = [0.6 0.6 0.6];    
col_wp_base     = [1 0 0];          
col_wp_nn_int   = [0.4940 0.1840 0.5560];   
col_tol         = [0.4 0.4 0.4];

sat_lim         = 0.4;
sat_color       = [1.00 0.45 0.45];
sat_color_t     = [0.75 0.75 0.75];
y_limits        = [-0.5 0.5];

for s = 1:numel(scenario_list)

    idxM  = sim_results(s).idx_neuro;
    idxMT = sim_results(s).idx_neuro_t;

    % -----------------------------
    % Neuro-NMPC trained with Nested
    % -----------------------------
    tM    = sim_results(s).ctrl(idxM).simtime(:);
    xM    = sim_results(s).ctrl(idxM).x_pos(:);
    yM    = sim_results(s).ctrl(idxM).y_pos(:);
    uLM   = sim_results(s).ctrl(idxM).vLeftSet(:);
    uRM   = sim_results(s).ctrl(idxM).vRightSet(:);
    xRefM = sim_results(s).ctrl(idxM).x_set(:);
    yRefM = sim_results(s).ctrl(idxM).y_set(:);

    % Unsaturated NN outputs for saturation detection
    vLM_unsat = sim_results(s).ctrl(idxM).v_left_nn(:);
    vRM_unsat = sim_results(s).ctrl(idxM).v_right_nn(:);

    % NN waypoint trajectory
    xWpNN = sim_results(s).ctrl(idxM).x_waypoint_nn(:);
    yWpNN = sim_results(s).ctrl(idxM).y_waypoint_nn(:);

    % -----------------------------
    % Neuro-NMPC trained with Terminal
    % -----------------------------
    tMT    = sim_results(s).ctrl(idxMT).simtime(:);
    xMT    = sim_results(s).ctrl(idxMT).x_pos(:);
    yMT    = sim_results(s).ctrl(idxMT).y_pos(:);
    uLMT   = sim_results(s).ctrl(idxMT).vLeftSet(:);
    uRMT   = sim_results(s).ctrl(idxMT).vRightSet(:);
    xRefMT = sim_results(s).ctrl(idxMT).x_set(:);
    yRefMT = sim_results(s).ctrl(idxMT).y_set(:);

    % Unsaturated terminal-trained NN outputs for saturation detection
    vLMT_unsat = sim_results(s).ctrl(idxMT).v_left_nn_t(:);
    vRMT_unsat = sim_results(s).ctrl(idxMT).v_right_nn_t(:);

    wps  = sim_results(s).waypoints;

    % ============================================================
    % Calculate controller metrics for this scenario
    % ============================================================

    metrics_x_neuro  = calculateControllerMetrics(xRefM, xM, tM);
    metrics_y_neuro  = calculateControllerMetrics(yRefM, yM, tM);
    metrics_neuro    = calculateOverallMetrics(metrics_x_neuro, metrics_y_neuro);

    metrics_x_neuro_t = calculateControllerMetrics(xRefMT, xMT, tMT);
    metrics_y_neuro_t = calculateControllerMetrics(yRefMT, yMT, tMT);
    metrics_neuro_t   = calculateOverallMetrics(metrics_x_neuro_t, metrics_y_neuro_t);

    % Driven distances
    dist_neuro   = sim_results(s).ctrl(idxM).dist(end);
    dist_neuro_t = sim_results(s).ctrl(idxMT).dist(end);

    % Legend strings
    neuro_leg_str  = sprintf('Neuro-NMPC (Nested) \n R^2=%.2f %% , RMSE=%.2f m , Dist.=%.2f m', ...
        metrics_neuro.R_squared, metrics_neuro.RMSE, dist_neuro);

    neuro_t_leg_str  = sprintf('Neuro-NMPC (Terminal) \n R^2=%.2f %% , RMSE=%.2f m , Dist.=%.2f m', ...
        metrics_neuro_t.R_squared, metrics_neuro_t.RMSE, dist_neuro_t);

    % Store metrics in results structure
    sim_results(s).metrics.neuro_x     = metrics_x_neuro;
    sim_results(s).metrics.neuro_y     = metrics_y_neuro;
    sim_results(s).metrics.neuro       = metrics_neuro;

    sim_results(s).metrics.neuro_t_x   = metrics_x_neuro_t;
    sim_results(s).metrics.neuro_t_y   = metrics_y_neuro_t;
    sim_results(s).metrics.neuro_t     = metrics_neuro_t;

    % --------------------------------
    % Extract intermediate NN waypoints
    % --------------------------------
    dWp = [true; abs(diff(xWpNN)) > 1e-6 | abs(diff(yWpNN)) > 1e-6];
    xWpUnique = xWpNN(dWp);
    yWpUnique = yWpNN(dWp);

    isBase = false(size(xWpUnique));
    for ii = 1:numel(xWpUnique)
        for jj = 1:size(wps,1)
            if norm([xWpUnique(ii)-wps(jj,1), yWpUnique(ii)-wps(jj,2)]) < 1e-6
                isBase(ii) = true;
                break;
            end
        end
    end

    xWpIntermediate = xWpUnique(~isBase);
    yWpIntermediate = yWpUnique(~isBase);

    % -----------------------------
    % Row 1: Trajectories
    % -----------------------------
    subplot(2,3,s); hold on; grid minor; axis equal;

    h_box = patch([0 20 20 0], [0 0 20 20], col_box, ...
          'EdgeColor', col_box, ...
          'LineStyle', '--', ...
          'LineWidth', 1.5, ...
          'FaceAlpha', 0.18);

    h_wp_base = plot(wps(:,1), wps(:,2), 'o', ...
        'Color', col_wp_base, ...
        'MarkerFaceColor', col_wp_base, ...
        'MarkerSize', 8);
    
    % --------------------------------
    % Waypoint labels with manual offsets
    % --------------------------------
    if s == 1
        % Scenario 1
        nLabel = 7;
        label_offsets = [...
            -0.8   0.8;
            -0.8   1.0;
             0.0   1.2;
             0.0   1.2;
             1.0   0.0;
             1.0  -0.8;
             0.0  -1.0];

    elseif s == 2
        % Scenario 2
        nLabel = 7;
        label_offsets = [...
            -1.0   0.8;
             1.0  -1.0;
            -0.5  -1.0;
            -1.0  -1.2;
             1.2  -0.2;
             0.0   1.4;
            -0.4  -1.2];

    elseif s == 3
        % Scenario 3
        nLabel = 5;
        label_offsets = [...
            -1.2   0.8;
            -1.0   1.4;
             1.4   1.0;
             1.2  -1.4;
            -0.8  -1.2];
    end
    
    for kk = 1:nLabel
        text(wps(kk,1) + label_offsets(kk,1), ...
             wps(kk,2) + label_offsets(kk,2), ...
             sprintf('%d', kk), ...
             'FontSize', 16, ...
             'FontWeight', 'bold', ...
             'Color', 'k', ...
             'HorizontalAlignment', 'center', ...
             'VerticalAlignment', 'middle');
    end

    if ~isempty(xWpIntermediate)
        h_wp_int = plot(xWpIntermediate, yWpIntermediate, 'o', ...
            'Color', col_wp_nn_int, ...
            'MarkerFaceColor', col_wp_nn_int, ...
            'MarkerSize', 8);
    else
        h_wp_int = plot(nan, nan, 'o', ...
            'Color', col_wp_nn_int, ...
            'MarkerFaceColor', col_wp_nn_int, ...
            'MarkerSize', 8);
    end

    h_neuro    = plot(xM,  yM,  '-',  'Color', col_neuro,   'LineWidth', 2.2);
    h_neuro_t  = plot(xMT, yMT, '--', 'Color', col_neuro_t, 'LineWidth', 2.2);

    h_start = plot(wps(1,1), wps(1,2), 's', ...
        'Color', [0 0.5 0], 'MarkerFaceColor', [0 0.8 0], 'MarkerSize', 8);

    xlabel('X [m]', 'FontSize', label_fntsz);
    ylabel('Y [m]', 'FontSize', label_fntsz);
    title(sprintf('%s', sim_results(s).scenario_name), ...
          'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);

    if s == 1
        legend([h_box, h_neuro, h_neuro_t, h_wp_base, h_wp_int, h_start], ...
               {'Training data region [0,20]x[0,20]', ...
                neuro_leg_str, neuro_t_leg_str, ...
                'Base waypoints', 'Intermediate NN waypoints', 'Start'}, ...
               'FontSize', legend_fntsz-2, 'Location', 'best');
    else
        legend([h_neuro, h_neuro_t], ...
               {neuro_leg_str, neuro_t_leg_str}, ...
               'FontSize', legend_fntsz-2, 'Location', 'best');
    end

    % -----------------------------
    % Row 2: Inputs with bounds + saturation shading
    % -----------------------------
    subplot(2,3,s+3); hold on; grid minor;

    sat_idx_neuro   = (abs(vLM_unsat)  > sat_lim) | (abs(vRM_unsat)  > sat_lim);
    sat_idx_neuro_t = (abs(vLMT_unsat) > sat_lim) | (abs(vRMT_unsat) > sat_lim);

    sat_regions = bwconncomp(sat_idx_neuro);

    patch_handle = [];
    for k = 1:sat_regions.NumObjects
        idx = sat_regions.PixelIdxList{k};

        h = patch([tM(idx(1)) tM(idx(end)) tM(idx(end)) tM(idx(1))], ...
                  [y_limits(1) y_limits(1) y_limits(2) y_limits(2)], ...
                  sat_color, ...
                  'EdgeColor', 'none', ...
                  'FaceAlpha', 0.8);

        if isempty(patch_handle)
            patch_handle = h;
        end
    end

    h_vmax1 = yline(v_max,  '--r', 'LineWidth', 1.5);
    h_vmax2 = yline(-v_max, '--g', 'LineWidth', 1.5);

    % Neuro trained with Nested
    h_uLM = plot(tM, vLM_unsat, '-',  'Color', col_neuro, 'LineWidth', 1.8);
    h_uRM = plot(tM, vRM_unsat, '-.', 'Color', [0 0 1],   'LineWidth', 2.0);

    % Neuro trained with Terminal
    h_uLMT = plot(tMT, vLMT_unsat, '--', 'Color', col_neuro_t, 'LineWidth', 1.8);
    h_uRMT = plot(tMT, vRMT_unsat, ':',  'Color', [0.3 0.3 0.3], 'LineWidth', 2.0);

    xlabel('t [s]', 'FontSize', label_fntsz);
    ylabel('Commanded velocity [m/s]', 'FontSize', label_fntsz);
    title(sprintf('%s: commanded inputs and actuator bounds', sim_results(s).scenario_name), ...
      'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);
    ylim(y_limits); xlim([0 sim_stop_time(s)])

    if s == 1 
        if isempty(patch_handle) 
            legend([h_vmax1, h_vmax2, h_uLM, h_uRM, h_uLMT, h_uRMT], ... 
                {'v_{max}', 'v_{min}', ...
                 'Unbounded Neuro(Nested) u_{left}', 'Unbounded Neuro(Nested) u_{right}', ...
                 'Unbounded Neuro(Terminal) u_{left}', 'Unbounded Neuro(Terminal) u_{right}'}, ... 
                'FontSize', legend_fntsz-2, 'Location', 'best'); 
        else 
            legend([patch_handle, h_vmax1, h_vmax2, h_uLM, h_uRM, h_uLMT, h_uRMT], ... 
                {'Neuro(Nested) saturation interval', 'v_{max}', 'v_{min}', ...
                 'Unbounded Neuro(Nested) u_{left}', 'Unbounded Neuro(Nested) u_{right}', ...
                 'Unbounded Neuro(Terminal) u_{left}', 'Unbounded Neuro(Terminal) u_{right}'}, ... 
                'FontSize', legend_fntsz-2, 'Location', 'best'); 
        end 
    else
        legend off; 
    end
    
    % ============================================================
    % Fallback statistics for Neuro-NMPC (Nested teacher)
    % ============================================================
    fb_idx_nested = sim_results(s).ctrl(idxM).nn_fb_active(:) > 0.5;
    fb_regions_nested = bwconncomp(fb_idx_nested);

    fb_ratio_nested = 100 * mean(fb_idx_nested);
    num_fb_regions_nested = fb_regions_nested.NumObjects;

    max_fb_dur_nested = 0;
    for kk = 1:fb_regions_nested.NumObjects
        idx = fb_regions_nested.PixelIdxList{kk};
        dur = tM(idx(end)) - tM(idx(1));
        if dur > max_fb_dur_nested
            max_fb_dur_nested = dur;
        end
    end

    % ============================================================
    % Fallback statistics for Neuro-NMPC (Terminal teacher)
    % ============================================================
    fb_idx_terminal = sim_results(s).ctrl(idxMT).nn_fb_active_t(:) > 0.5;
    fb_regions_terminal = bwconncomp(fb_idx_terminal);

    fb_ratio_terminal = 100 * mean(fb_idx_terminal);
    num_fb_regions_terminal = fb_regions_terminal.NumObjects;

    max_fb_dur_terminal = 0;
    for kk = 1:fb_regions_terminal.NumObjects
        idx = fb_regions_terminal.PixelIdxList{kk};
        dur = tMT(idx(end)) - tMT(idx(1));
        if dur > max_fb_dur_terminal
            max_fb_dur_terminal = dur;
        end
    end

    % ============================================================
    % Store fallback statistics in results structure
    % ============================================================
    sim_results(s).fb_stats.nested.ratio    = fb_ratio_nested;
    sim_results(s).fb_stats.nested.episodes = num_fb_regions_nested;
    sim_results(s).fb_stats.nested.longest  = max_fb_dur_nested;

    sim_results(s).fb_stats.terminal.ratio    = fb_ratio_terminal;
    sim_results(s).fb_stats.terminal.episodes = num_fb_regions_terminal;
    sim_results(s).fb_stats.terminal.longest  = max_fb_dur_terminal;

    % ============================================================
    % Saturation statistics for Neuro-NMPC (Nested teacher)
    % ============================================================
    sat_ratio_nested = 100 * mean(sat_idx_neuro);
    num_sat_regions_nested = sat_regions.NumObjects;

    max_sat_dur_nested = 0;
    for kk = 1:sat_regions.NumObjects
        idx = sat_regions.PixelIdxList{kk};
        dur = tM(idx(end)) - tM(idx(1));
        if dur > max_sat_dur_nested
            max_sat_dur_nested = dur;
        end
    end

    max_violation_nested = max([ ...
        max(abs(vLM_unsat) - sat_lim), ...
        max(abs(vRM_unsat) - sat_lim), ...
        0]);

    % ============================================================
    % Saturation statistics for Neuro-NMPC (Terminal teacher)
    % ============================================================
    sat_regions_t = bwconncomp(sat_idx_neuro_t);

    sat_ratio_terminal = 100 * mean(sat_idx_neuro_t);
    num_sat_regions_terminal = sat_regions_t.NumObjects;

    max_sat_dur_terminal = 0;
    for kk = 1:sat_regions_t.NumObjects
        idx = sat_regions_t.PixelIdxList{kk};
        dur = tMT(idx(end)) - tMT(idx(1));
        if dur > max_sat_dur_terminal
            max_sat_dur_terminal = dur;
        end
    end

    max_violation_terminal = max([ ...
        max(abs(vLMT_unsat) - sat_lim), ...
        max(abs(vRMT_unsat) - sat_lim), ...
        0]);

    % ============================================================
    % Store statistics in results structure
    % ============================================================
    sim_results(s).sat_stats.nested.ratio          = sat_ratio_nested;
    sim_results(s).sat_stats.nested.episodes       = num_sat_regions_nested;
    sim_results(s).sat_stats.nested.longest        = max_sat_dur_nested;
    sim_results(s).sat_stats.nested.peak_violation = max_violation_nested;

    sim_results(s).sat_stats.terminal.ratio          = sat_ratio_terminal;
    sim_results(s).sat_stats.terminal.episodes       = num_sat_regions_terminal;
    sim_results(s).sat_stats.terminal.longest        = max_sat_dur_terminal;
    sim_results(s).sat_stats.terminal.peak_violation = max_violation_terminal;

    % ============================================================
    % Text box with both controller statistics
    % ============================================================
    txt = sprintf([ ...
        'Saturation ratio: %.1f %% (Nested) | %.1f %% (Terminal)\n' ...
        'Saturation episodes: %d (Nested) | %d (Terminal)\n' ...
        'Longest sat. episode: %.1f s (Nested) | %.1f s (Terminal)\n' ...
        'Peak violation: %.3f m/s (Nested) | %.3f m/s (Terminal)\n' ...
        'Fallback ratio: %.1f %% (Nested) | %.1f %% (Terminal)\n' ...
        'Fallback episodes: %d (Nested) | %d (Terminal)\n' ...
        'Longest fb. episode: %.1f s (Nested) | %.1f s (Terminal)'], ...
        sat_ratio_nested, sat_ratio_terminal, ...
        num_sat_regions_nested, num_sat_regions_terminal, ...
        max_sat_dur_nested, max_sat_dur_terminal, ...
        max_violation_nested, max_violation_terminal, ...
        fb_ratio_nested, fb_ratio_terminal, ...
        num_fb_regions_nested, num_fb_regions_terminal, ...
        max_fb_dur_nested, max_fb_dur_terminal);

    text(0.50, 0.02, txt, ...
        'Units', 'normalized', ...
        'HorizontalAlignment', 'left', ...
        'VerticalAlignment', 'bottom', ...
        'BackgroundColor', 'w', ...
        'EdgeColor', [0.6 0.6 0.6], ...
        'Margin', 6, ...
        'FontSize', 12);

end


figName = 'nested_terminal_saturation_fallback_simulation';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);

%% ============================================================
% Extra figure: saturation statistics table
% ============================================================
scenario_col     = cell(numel(scenario_list)*2, 1);
model_col        = cell(numel(scenario_list)*2, 1);
sat_ratio_col    = zeros(numel(scenario_list)*2, 1);
sat_episodes_col = zeros(numel(scenario_list)*2, 1);
sat_longest_col  = zeros(numel(scenario_list)*2, 1);
peak_col         = zeros(numel(scenario_list)*2, 1);
fb_ratio_col     = zeros(numel(scenario_list)*2, 1);
fb_episodes_col  = zeros(numel(scenario_list)*2, 1);
fb_longest_col   = zeros(numel(scenario_list)*2, 1);

row = 1;
for s = 1:numel(scenario_list)

    % Neuro trained with Nested
    scenario_col{row}      = sim_results(s).scenario_name;
    model_col{row}         = 'Neuro-NMPC (Nested)';
    sat_ratio_col(row)     = sim_results(s).sat_stats.nested.ratio;
    sat_episodes_col(row)  = sim_results(s).sat_stats.nested.episodes;
    sat_longest_col(row)   = sim_results(s).sat_stats.nested.longest;
    peak_col(row)          = sim_results(s).sat_stats.nested.peak_violation;
    fb_ratio_col(row)      = sim_results(s).fb_stats.nested.ratio;
    fb_episodes_col(row)   = sim_results(s).fb_stats.nested.episodes;
    fb_longest_col(row)    = sim_results(s).fb_stats.nested.longest;
    row = row + 1;

    % Neuro trained with Terminal
    scenario_col{row}      = sim_results(s).scenario_name;
    model_col{row}         = 'Neuro-NMPC (Terminal)';
    sat_ratio_col(row)     = sim_results(s).sat_stats.terminal.ratio;
    sat_episodes_col(row)  = sim_results(s).sat_stats.terminal.episodes;
    sat_longest_col(row)   = sim_results(s).sat_stats.terminal.longest;
    peak_col(row)          = sim_results(s).sat_stats.terminal.peak_violation;
    fb_ratio_col(row)      = sim_results(s).fb_stats.terminal.ratio;
    fb_episodes_col(row)   = sim_results(s).fb_stats.terminal.episodes;
    fb_longest_col(row)    = sim_results(s).fb_stats.terminal.longest;
    row = row + 1;
end

sat_table = table( ...
    scenario_col, ...
    model_col, ...
    sat_ratio_col, ...
    sat_episodes_col, ...
    sat_longest_col, ...
    peak_col, ...
    fb_ratio_col, ...
    fb_episodes_col, ...
    fb_longest_col, ...
    'VariableNames', { ...
        'Scenario', ...
        'Model', ...
        'SatRatio_percent', ...
        'SatEpisodes', ...
        'SatLongest_s', ...
        'PeakViolation_mps', ...
        'FbRatio_percent', ...
        'FbEpisodes', ...
        'FbLongest_s'});

figure(21); clf;
set(gcf, 'Position', [100 100 1850 340], 'Color', 'w');

uitable('Data', table2cell(sat_table), ...
        'ColumnName', sat_table.Properties.VariableNames, ...
        'RowName', [], ...
        'Units', 'normalized', ...
        'Position', [0.02 0.02 0.96 0.96], ...
        'FontSize', 12);

figName = 'terminal_nested_neuro_nmpc_statistics_table.fig';
savefig(gcf, figName);



