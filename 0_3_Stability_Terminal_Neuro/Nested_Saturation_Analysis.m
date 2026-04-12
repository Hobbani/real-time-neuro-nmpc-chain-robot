%% Saturation analysis for  nested-neuro-nmpc
% Author: Hobbani
% Date: 01.04.2026
load('nested_neuro_nmpc_saturation_data.mat');

%% Plot first two rows of the final 3x2 figure
figure(20); clf;
set(gcf, 'Position', [50 50 2500 1200]);

% Colors
col_nested      = [0 0 1];        
col_neuro       = [0 0 0];         
col_box         = [0.6 0.6 0.6];  
col_wp_base     = [1 0 0];         
col_wp_nn_int   = [0.4940 0.1840 0.5560];   
col_tol         = [0.4 0.4 0.4];

sat_lim         = 0.4;
sat_color       = [1.00 0.45 0.45];
y_limits        = [-0.5 0.5];

for s = 1:numel(scenario_list)

    idxN = sim_results(s).idx_nested;
    idxM = sim_results(s).idx_neuro;

    tN   = sim_results(s).ctrl(idxN).simtime(:);
    xN   = sim_results(s).ctrl(idxN).x_pos(:);
    yN   = sim_results(s).ctrl(idxN).y_pos(:);
    uLN  = sim_results(s).ctrl(idxN).vLeftSet(:);
    uRN  = sim_results(s).ctrl(idxN).vRightSet(:);
    xRefN = sim_results(s).ctrl(idxN).x_set(:);
    yRefN = sim_results(s).ctrl(idxN).y_set(:);

    tM   = sim_results(s).ctrl(idxM).simtime(:);
    xM   = sim_results(s).ctrl(idxM).x_pos(:);
    yM   = sim_results(s).ctrl(idxM).y_pos(:);
    uLM  = sim_results(s).ctrl(idxM).vLeftSet(:);
    uRM  = sim_results(s).ctrl(idxM).vRightSet(:);
    xRefM = sim_results(s).ctrl(idxM).x_set(:);
    yRefM = sim_results(s).ctrl(idxM).y_set(:);

    % Unsaturated NN outputs for saturation detection
    vLM_unsat = sim_results(s).ctrl(idxM).v_left_nn(:);
    vRM_unsat = sim_results(s).ctrl(idxM).v_right_nn(:);

    % NN waypoint trajectory
    xWpNN = sim_results(s).ctrl(idxM).x_waypoint_nn(:);
    yWpNN = sim_results(s).ctrl(idxM).y_waypoint_nn(:);

    wps  = sim_results(s).waypoints;

    % ============================================================
    % Calculate controller metrics for this scenario
    % ============================================================
    metrics_x_nested = calculateControllerMetrics(xRefN, xN, tN);
    metrics_y_nested = calculateControllerMetrics(yRefN, yN, tN);
    metrics_nested   = calculateOverallMetrics(metrics_x_nested, metrics_y_nested);

    metrics_x_neuro  = calculateControllerMetrics(xRefM, xM, tM);
    metrics_y_neuro  = calculateControllerMetrics(yRefM, yM, tM);
    metrics_neuro    = calculateOverallMetrics(metrics_x_neuro, metrics_y_neuro);

    % Legend strings
    nested_leg_str = sprintf('Nested-NMPC | R^2=%.2f %% , RMSE=%.2f m', ...
        metrics_nested.R_squared, metrics_nested.RMSE);

    neuro_leg_str  = sprintf('Neuro-NMPC | R^2=%.2f %% , RMSE=%.2f m', ...
        metrics_neuro.R_squared, metrics_neuro.RMSE);

    % Store metrics in results structure
    sim_results(s).metrics.nested_x = metrics_x_nested;
    sim_results(s).metrics.nested_y = metrics_y_nested;
    sim_results(s).metrics.nested   = metrics_nested;

    sim_results(s).metrics.neuro_x  = metrics_x_neuro;
    sim_results(s).metrics.neuro_y  = metrics_y_neuro;
    sim_results(s).metrics.neuro    = metrics_neuro;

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
    subplot(2,2,s); hold on; grid minor; axis equal;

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
        % Scenario 1: label all 7 waypoints
        nLabel = 7;
    
        % [dx dy] offsets for labels 1..7
        label_offsets = [...
            -1.0   0.8;   % 1
             1.0   -1;   % 2
             -0.5   -1;   % 3
            -1.0  -1.2;   % 4
             1.2  -0.2;   % 5
             0.0  1.4;   % 6
            -0.4  -1.2];  % 7
    
    elseif s == 2
        % Scenario 2: label only first 5 waypoints
        nLabel = 5;
    
        % [dx dy] offsets for labels 1..5
        label_offsets = [...
             -1.2   0.8;   % 1
            -1  1.4;   % 2
             1.4  1.0;   % 3
             1.2   -1.4;   % 4
            -0.8   -1.2];  % 5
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

    h_nested = plot(xN, yN, '-', 'Color', col_nested, 'LineWidth', 2.2);
    h_neuro  = plot(xM, yM, '-', 'Color', col_neuro,  'LineWidth', 2.2);

    h_start = plot(wps(1,1), wps(1,2), 's', ...
        'Color', [0 0.5 0], 'MarkerFaceColor', [0 0.8 0], 'MarkerSize', 8);

    xlabel('X [m]', 'FontSize', label_fntsz);
    ylabel('Y [m]', 'FontSize', label_fntsz);
    title(sprintf('%s', sim_results(s).scenario_name), ...
          'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);

    if s == 1
        legend([h_box, h_nested, h_neuro, h_wp_base, h_wp_int, h_start], ...
               {'Training data region [0,20]x[0,20]', nested_leg_str, neuro_leg_str, ...
                'Base waypoints', 'Intermediate NN waypoints', 'Start'}, ...
               'FontSize', legend_fntsz-2, 'Location', 'best');
    elseif s == 2
        legend([h_nested, h_neuro], ...
               {nested_leg_str, neuro_leg_str}, ...
               'FontSize', legend_fntsz-2, 'Location', 'best');
    end

    % -----------------------------
    % Row 2: Inputs with bounds + saturation shading
    % -----------------------------
    subplot(2,2,s+2); hold on; grid minor;

    sat_idx_neuro = (abs(vLM_unsat) > sat_lim) | (abs(vRM_unsat) > sat_lim);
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

    h_uLM = plot(tM, vLM_unsat, '-',  'Color', col_neuro, 'LineWidth', 1.8);
    h_uRM = plot(tM, vRM_unsat, '-.', 'Color', [0 0 1], 'LineWidth', 2.0);

    xlabel('t [s]', 'FontSize', label_fntsz);
    ylabel('Commanded velocity [m/s]', 'FontSize', label_fntsz);
    title(sprintf('Scenario %.i: commanded inputs and actuator bounds', s), ...
          'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);
    ylim(y_limits); xlim([0 sim_stop_time(s)])

    if s == 1 
        % keep legend in third subplot 
        if isempty(patch_handle) 
            legend([h_vmax1, h_vmax2, h_uLN, h_uRN, h_uLM, h_uRM], ... 
                {'v_{max}', 'v_{min}', ... 
                'Unbounded Neuro u_{left}', 'Unbounded Neuro u_{right}'}, ... 
                'FontSize', legend_fntsz-2, 'Location', 'best'); 
        else 
            legend([patch_handle, h_vmax1, h_vmax2, h_uLM, h_uRM], ... 
                {'Neuro saturation interval', 'v_{max}', 'v_{min}', ... 
                'Unbounded Neuro u_{left}', 'Unbounded Neuro u_{right}'}, ... 
                'FontSize', legend_fntsz-2, 'Location', 'best'); 
        end 
    elseif s == 2 
        % remove legend in fourth subplot 
        legend off; 
    end

    sat_ratio = 100*mean(sat_idx_neuro);
    num_sat_regions = sat_regions.NumObjects;
    
    max_sat_dur = 0;
    max_violation = 0;
    
    for kk = 1:sat_regions.NumObjects
        idx = sat_regions.PixelIdxList{kk};
        dur = tM(idx(end)) - tM(idx(1));
        if dur > max_sat_dur
            max_sat_dur = dur;
        end
    end
    
    max_violation = max([max(abs(vLM_unsat)-sat_lim), max(abs(vRM_unsat)-sat_lim), 0]);
    
    txt = sprintf(['Saturation ratio: %.1f %%\n' ...
                   'Episodes: %d\n' ...
                   'Longest episode: %.1f s\n' ...
                   'Peak violation: %.3f m/s'], ...
                   sat_ratio, num_sat_regions, max_sat_dur, max_violation);
    
    text(0.7, 0.02, txt, ...
    'Units', 'normalized', ...
    'HorizontalAlignment', 'left', ...
    'VerticalAlignment', 'bottom', ...
    'BackgroundColor', 'w', ...
    'EdgeColor', [0.6 0.6 0.6], ...
    'Margin', 6, ...
    'FontSize', 16);

end

figName = 'nested_saturation_simulation';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);

%% Quick summary in command window
fprintf('\n\n==================== SUMMARY ====================\n');
for s = 1:numel(scenario_list)
    idxN = sim_results(s).idx_nested;
    idxM = sim_results(s).idx_neuro;

    fprintf('\n%s\n', sim_results(s).scenario_name);

    fprintf('  Nested-NMPC final position: [%.3f, %.3f]\n', ...
        sim_results(s).ctrl(idxN).x_pos(end), sim_results(s).ctrl(idxN).y_pos(end));

    fprintf('  Neuro-NMPC  final position: [%.3f, %.3f]\n', ...
        sim_results(s).ctrl(idxM).x_pos(end), sim_results(s).ctrl(idxM).y_pos(end));

    fprintf('  Nested overall metrics: R^2 = %.2f %% , RMSE = %.2f m\n', ...
        sim_results(s).metrics.nested.R_squared, sim_results(s).metrics.nested.RMSE);

    fprintf('  Neuro  overall metrics: R^2 = %.2f %% , RMSE = %.2f m\n', ...
        sim_results(s).metrics.neuro.R_squared, sim_results(s).metrics.neuro.RMSE);

    fprintf('  Nested input range left/right: [%.3f, %.3f] / [%.3f, %.3f]\n', ...
        min(sim_results(s).ctrl(idxN).vLeftSet), max(sim_results(s).ctrl(idxN).vLeftSet), ...
        min(sim_results(s).ctrl(idxN).vRightSet), max(sim_results(s).ctrl(idxN).vRightSet));

    fprintf('  Neuro  input range left/right: [%.3f, %.3f] / [%.3f, %.3f]\n', ...
        min(sim_results(s).ctrl(idxM).vLeftSet), max(sim_results(s).ctrl(idxM).vLeftSet), ...
        min(sim_results(s).ctrl(idxM).vRightSet), max(sim_results(s).ctrl(idxM).vRightSet));
end
fprintf('=================================================\n');