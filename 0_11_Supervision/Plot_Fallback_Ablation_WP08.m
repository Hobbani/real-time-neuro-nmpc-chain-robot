%% Figure 13. Segmentation and fallback ablation from the four saved simulations
% Author: Hobbani
% Shading shows executed fallback when enabled and offline monitor rejection
% otherwise. Clipping is counted above 0.01 m/s on applied network commands.
% The reference case uses both mechanisms.
%
%   Output: Figure_13.png (600 dpi) and the statistics in the command window.
%   Run from 0_11_Supervision (the .mat lives in 0_4_Stability_Terminal_Neuro).

clear; close all; clc;

%% Plot settings (same as the other figures of the paper)
title_fntsz     = 18;
legend_fntsz    = 17;
label_fntsz     = 16;
ticks_fntsz     = 16;
box_fntsz       = 15;

%% Data
S           = load(fullfile('..', '0_4_Stability_Terminal_Neuro', 'nested_neuro_nmpc_fallback_data.mat'), ...
                   'sim_results', 'waypoints', 'sim_stop_time');
R           = S.sim_results;
waypoints   = S.waypoints;
v_max       = 0.4;
clip_thr    = 0.01;
y_limits    = [-0.5 0.5];

%% Statistics of all four cases
for c = 1:numel(R)
    R(c).stats = case_stats(R(c), v_max, clip_thr);
end

fprintf('\n%-55s %8s %8s %8s %8s %8s %8s\n', 'Case', 'R2[%]', 'RMSE[m]', 'fb[%]', 'episodes', 'long[s]', 'clip[%]');
for c = 1:numel(R)
    st = R(c).stats;
    fprintf('%-55s %8.2f %8.2f %8.1f %8d %8.1f %8.1f\n', R(c).name, R(c).metrics.R_squared, ...
        R(c).metrics.RMSE, st.fb_ratio, st.n_ep, st.longest, st.clip_share);
end

%% Figure
col_ref     = [0 0 1];
col_cmp     = [0 0 0];
col_box     = [0.6 0.6 0.6];
col_wp      = [1 0 0];
col_start   = [0 0.8 0];
col_exec    = [1.00 0.55 0.55];     % executed fallback
col_mon     = [0.75 0.75 0.75];     % passive monitor only

ref         = R(1);
cmp_idx     = [2 3 4];

fig = figure(30); clf;
set(fig, 'Position', [50 50 3600 1200], 'Color', 'w');

for col = 1:3
    cmp = R(cmp_idx(col));

    ref_leg = sprintf('Neuro (segmenter on, fallback on)\nR^2 = %.2f %%, RMSE = %.2f m', ...
        ref.metrics.R_squared, ref.metrics.RMSE);
    cmp_leg = sprintf('Neuro (segmenter %s, fallback %s)\nR^2 = %.2f %%, RMSE = %.2f m', ...
        onoff(cmp.do_segmenter), onoff(cmp.do_fallback), cmp.metrics.R_squared, cmp.metrics.RMSE);

    % ---------------- Row 1: trajectories ----------------
    subplot(2,3,col); hold on; grid minor; axis equal;
    h_box   = patch([0 20 20 0], [0 0 20 20], col_box, 'EdgeColor', col_box, ...
                    'LineStyle', '--', 'LineWidth', 1.5, 'FaceAlpha', 0.18);
    h_wp    = plot(waypoints(:,1), waypoints(:,2), 'o', 'Color', col_wp, ...
                   'MarkerFaceColor', col_wp, 'MarkerSize', 8);
    h_start = plot(waypoints(1,1), waypoints(1,2), 's', 'Color', [0 0.5 0], ...
                   'MarkerFaceColor', col_start, 'MarkerSize', 8);
    h_ref   = plot(ref.x_pos, ref.y_pos, '-', 'Color', col_ref, 'LineWidth', 2.3);
    h_cmp   = plot(cmp.x_pos, cmp.y_pos, '-', 'Color', col_cmp, 'LineWidth', 2.3);
    xlabel('X [m]', 'FontSize', label_fntsz);
    ylabel('Y [m]', 'FontSize', label_fntsz);
    title(strrep(cmp.name, 'Scenario 2: ', ''), 'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);
    if col == 1
        legend([h_box h_ref h_cmp h_wp h_start], ...
            {'Training data region [0,20]x[0,20]', ref_leg, cmp_leg, 'Base waypoints', 'Start'}, ...
            'FontSize', legend_fntsz-2, 'Location', 'best');
    else
        legend([h_ref h_cmp], {ref_leg, cmp_leg}, 'FontSize', legend_fntsz-2, 'Location', 'best');
    end

    % ---------------- Row 2: applied commands + fallback episodes ----------------
    subplot(2,3,col+3); hold on; grid minor;
    t   = cmp.simtime(:);
    fb  = cmp.nn_fb_active(:) > 0.5;
    if cmp.do_fallback
        col_patch = col_exec;  patch_lbl = 'Fallback executed';
    else
        col_patch = col_mon;   patch_lbl = 'Monitor would reject (not executed)';
    end
    h_patch = shade_episodes(t, fb, y_limits, col_patch);

    h_vmax1 = yline( v_max, '--r', 'LineWidth', 2.0);
    h_vmax2 = yline(-v_max, '--g', 'LineWidth', 2.0);
    h_l     = plot(t, cmp.v_left_nn_fb,  '-',  'Color', col_cmp, 'LineWidth', 1.8);
    h_r     = plot(t, cmp.v_right_nn_fb, '--', 'Color', [0 0 1], 'LineWidth', 1.8);

    xlabel('t [s]', 'FontSize', label_fntsz);
    ylabel('Applied command [m/s]', 'FontSize', label_fntsz);
    title(strrep(cmp.name, 'Scenario 2: ', ''), 'FontSize', title_fntsz, 'FontWeight', 'bold');
    set(gca, 'FontSize', ticks_fntsz);
    ylim(y_limits); xlim([0 t(end)]);

    hh = [h_vmax1 h_vmax2 h_l h_r]; ll = {'v_{max}', 'v_{min}', 'u_{left}', 'u_{right}'};
    if ~isempty(h_patch), hh = [h_patch hh]; ll = [{patch_lbl} ll]; end
    legend(hh, ll, 'FontSize', legend_fntsz-2, 'Location', 'southwest');

    % Statistics box: this case and the reference
    st  = cmp.stats;  sr = ref.stats;
    if cmp.do_fallback, kind = 'Executed fallback'; else, kind = 'Passive monitor (not executed)'; end
    txt = sprintf(['%s:\n  share %.1f %%, %d episodes, longest %.1f s\n' ...
                   '  applied commands clipped > %.2f m/s: %.1f %%\n' ...
                   'Reference (seg. on, fallback on), executed:\n' ...
                   '  share %.1f %%, %d episodes, longest %.1f s'], ...
                   kind, st.fb_ratio, st.n_ep, st.longest, clip_thr, st.clip_share, ...
                   sr.fb_ratio, sr.n_ep, sr.longest);
    text(0.99, 0.02, txt, 'Units', 'normalized', 'HorizontalAlignment', 'right', ...
        'VerticalAlignment', 'bottom', 'BackgroundColor', 'w', 'EdgeColor', [0.6 0.6 0.6], ...
        'Margin', 6, 'FontSize', box_fntsz);
end

exportgraphics(fig, 'Figure_13.png', 'Resolution', 600);
fprintf('\nSaved Figure_13.png\n');

%% ------------------------------------------------------------------------
function st = case_stats(r, v_max, clip_thr)
    t       = r.simtime(:);
    fb      = r.nn_fb_active(:) > 0.5;
    cc      = bwconncomp(fb);
    longest = 0;
    for k = 1:cc.NumObjects
        idx = cc.PixelIdxList{k};
        longest = max(longest, t(idx(end)) - t(idx(1)));   % same convention as the submitted figure
    end
    excess  = max(max(abs(r.v_left_nn(:)), abs(r.v_right_nn(:))) - v_max, 0);
    if r.do_fallback
        applied = ~fb;      % network command applied only outside the fallback
    else
        applied = true(size(fb));
    end
    st.fb_ratio   = 100*mean(fb);
    st.n_ep       = cc.NumObjects;
    st.longest    = longest;
    st.clip_share = 100*mean(excess(applied) > clip_thr);
end

function h = shade_episodes(t, mask, yl, col)
    h  = [];
    cc = bwconncomp(mask);
    for k = 1:cc.NumObjects
        idx = cc.PixelIdxList{k};
        hp  = patch([t(idx(1)) t(idx(end)) t(idx(end)) t(idx(1))], [yl(1) yl(1) yl(2) yl(2)], ...
                    col, 'EdgeColor', 'none', 'FaceAlpha', 0.6);
        if isempty(h), h = hp; end
    end
end

function s = onoff(x)
    if x, s = 'on'; else, s = 'off'; end
end
