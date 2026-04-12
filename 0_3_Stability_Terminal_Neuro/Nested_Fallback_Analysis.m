%% Saturation analysis for  nested-neuro-nmpc
% Author: Hobbani
% Date: 01.04.2026

clear; close all; clc;
load('nested_neuro_nmpc_fallback_data.mat');

%   Neuro with segmenter + fallback   vs   Neuro without segmenter + with fallback
%   Neuro with segmenter + fallback   vs   Neuro without segmenter + without fallback
%   Neuro with segmenter + fallback   vs   Neuro with segmenter + without fallback

%% Figure
figure(30); clf;
set(gcf, 'Position', [50 50 3600 1200]);

col_ref         = [0 0 1];            
col_cmp         = [0 0 0];           
col_box         = [0.6 0.6 0.6];       
col_wp_base     = [1 0 0];         
col_start       = [0 0.8 0];         
col_fb_ref      = [0.55 0.75 1.00];    
col_fb_cmp      = [1.00 0.70 0.70];    
y_limits        = [-0.5 0.5];
ref = sim_results(1);
cmp_indices = [2 3 4];
for col = 1:3
    cmp = sim_results(cmp_indices(col));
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

figName = 'nested_fallback_simulation';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);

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