%% Synchronize and plot real-world ROS 2 bags for scenarios 0..3
% Author: Hobbani
% Date: 03.04.2026

clear; clc; close all;

%% ---------- CONFIG ----------
scenarios    = 0:3;
dT           = 0.1;
max_samples_safety = 5e6;
verbose_time_unit_detection = false;

keep_modes = [3 4 5];   % 3: Terminal, 4: Nested, 5: Neuro

% Topic specs
topicSpecs = [ ...
    struct("key","ctrl_mode",          "name","/ctrl_mode",            "type","float"); ...
    struct("key","do_auto_nav",        "name","/do_auto_nav",          "type","bool" ); ...
    struct("key","driven_dist",        "name","/driven_dist",          "type","float"); ...
    struct("key","left_ctrl_vel_set",  "name","/left_ctrl_vel_set",    "type","float"); ...
    struct("key","left_vel_ekf",       "name","/left_vel_ekf",         "type","float"); ...
    struct("key","left_motor_vel",     "name","/left_motor_vel",       "type","float"); ...
    struct("key","left_motor_vel_f",   "name","/left_motor_vel_f",     "type","float"); ...
    struct("key","odom_theta",         "name","/odom_theta",           "type","float"); ...
    struct("key","odom_theta_ekf",     "name","/odom_theta_ekf",       "type","float"); ...
    struct("key","odom_theta_o",       "name","/odom_theta_o",         "type","float"); ...
    struct("key","odom_x",             "name","/odom_x",               "type","float"); ...
    struct("key","odom_x_ekf",         "name","/odom_x_ekf",           "type","float"); ...
    struct("key","odom_x_o",           "name","/odom_x_o",             "type","float"); ...
    struct("key","odom_y",             "name","/odom_y",               "type","float"); ...
    struct("key","odom_y_ekf",         "name","/odom_y_ekf",           "type","float"); ...
    struct("key","odom_y_o",           "name","/odom_y_o",             "type","float"); ...
    struct("key","right_ctrl_vel_set", "name","/right_ctrl_vel_set",   "type","float"); ...
    struct("key","right_motor_vel_f",  "name","/right_motor_vel_f",    "type","float"); ...
    struct("key","right_motor_vel",    "name","/right_motor_vel",      "type","float"); ...
    struct("key","right_vel_ekf",      "name","/right_vel_ekf",        "type","float"); ...
    struct("key","x_set",              "name","/x_set",                "type","float"); ...
    struct("key","y_set",              "name","/y_set",                "type","float"); ...
    struct("key","ctrl_runtime",       "name","/ctrl_runtime",         "type","float"); ...
    struct("key","ctrl_optim_iter",    "name","/ctrl_optim_iter",      "type","float"); ...
    struct("key","goal_reached",       "name","/goal_reached",         "type","bool" ) ...
];

%% ---------- Cosmetics ----------
title_fntsz = 18; legend_fntsz = 17; label_fntsz  = 16; ticks_fntsz  = 16;
Colors = {'g','b','k'};   % keep exactly as in your current script

controller_order = {'Terminal-NMPC','Nested-NMPC','Neuro-NMPC'};

%% ---------- Waypoints ----------
waypoints_all = cell(1,4);
waypoints_all{1} = [0 0; 8 1; 7 4; -3 5; -6 1; -4 -4; 0 0];
waypoints_all{2} = [0 0; 7 3; 0 3; 7 0; 0 0; 0 0; 0 0];
waypoints_all{3} = [0 0; 4 2; 8 -1; 12 3; 16 0; 12 -4; 6 -2; 0 0];
waypoints_all{4} = [0 0; 10 6; 22 8; 28 -2; 18 -10; 4 -12; -8 -4; 0 0];

% Waypoint label settings
label_counts = [6, 4, 7, 7];  

label_offsets = cell(1,4);

% Scenario 1: [0 0; 8 1; 7 4; -3 5; -6 1; -4 -4; 0 0]
label_offsets{1} = [ ...
     0.35, -0.45;   % 1
     0.5,  0.20;   % 2
     0.45,  0.20;   % 3
    -0.45,  0.20;   % 4
    -0.45,  0.00;   % 5
     -0.45, 0.1];  % 6

% Scenario 2: [0 0; 7 3; 0 3; 7 0; 0 0; 0 0; 0 0]
label_offsets{2} = [ ...
    -0.1, -0.1;   % 1
     0.1,  0.1;   % 2
    -0.1,  0.1;   % 3
     0.1, -0.1];  % 4

% Scenario 3: [0 0; 4 2; 8 -1; 12 3; 16 0; 12 -4; 6 -2; 0 0]
label_offsets{3} = [ ...
    -0.0,  0.45;   % 1
     0.00,  0.45;   % 2
     0.00, -0.45;   % 3
     0.00,  0.30;   % 4
     -0.5,  0.00;   % 5
     0.00, 0.5;   % 6
     0.00, -0.45];  % 7

% Scenario 4: [0 0; 10 6; 22 8; 28 -2; 18 -10; 4 -12; -8 -4; 0 0]
label_offsets{4} = [ ...
    -0.35, -0.8;   % 1
     0.00,  0.80;   % 2
     0.00,  -0.80;   % 3
     0.8,  0.00;   % 4
     0.00, 1;   % 5
     0.00, 0.8;   % 6
    -0.5,  0.00];  % 7

% One zoom waypoint per scenario
zoom_wp_idx  = [2, 2, 4, 5];
zoom_half    = [0.35, 0.35, 0.45, 0.6];

%% ---------- Storage ----------
allScenarioData = cell(1, numel(scenarios));
summaryRows = {};

%% ===================== MAIN LOOP OVER SCENARIOS =====================
for s = 1:numel(scenarios)
    scenario = scenarios(s);

    date_folder = "2026-03-28/sc" + num2str(scenario);
    bag_glob    = "sc" + num2str(scenario) + "_auto_nav_ctrl*";
    save_mat    = "auto_nav_sync_sc" + num2str(scenario) + ".mat";

    %% ---------------- Find bags ----------------
    bagDirs = dir(fullfile(date_folder, bag_glob));
    bagDirs = bagDirs([bagDirs.isdir]);
    if isempty(bagDirs)
        error("No bag folders found with pattern '%s' in %s", bag_glob, date_folder);
    end

    keep = false(size(bagDirs));
    modes = nan(size(bagDirs));
    for i = 1:numel(bagDirs)
        tok = regexp(bagDirs(i).name, '^sc\d+_auto_nav_ctrl(\d+)_', 'tokens', 'once');
        if ~isempty(tok)
            m = str2double(tok{1});
            modes(i) = m;
            keep(i) = ismember(m, keep_modes);
        end
    end
    bagDirs = bagDirs(keep);
    modes   = modes(keep);

    if isempty(bagDirs)
        error("No matching bags for scenario %d.", scenario);
    end

    [~, order] = ismember(modes, keep_modes);
    [~, idx]   = sort(order);
    bagDirs    = bagDirs(idx);
    modes      = modes(idx);

    fprintf("\nScenario %d: found %d bag folders (modes: %s)\n", scenario, numel(bagDirs), num2str(modes(:).'));

    %% ---------------- Synchronize each bag ----------------
    bagsync = struct([]);

    for i = 1:numel(bagDirs)
        bagFolder = fullfile(bagDirs(i).folder, bagDirs(i).name);
        mode = modes(i);

        switch mode
            case 3, mode_name = "Terminal-NMPC";
            case 4, mode_name = "Nested-NMPC";
            case 5, mode_name = "Neuro-NMPC";
            otherwise, mode_name = "Unknown";
        end

        try
            bag = ros2bagreader(bagFolder);
        catch
            db3 = dir(fullfile(bagFolder, "*.db3"));
            if isempty(db3)
                warning("Skipping %s (no db3).", bagDirs(i).name);
                continue;
            end
            bag = ros2bagreader(fullfile(db3(1).folder, db3(1).name));
        end

        T_abs = struct();
        Y     = struct();
        present = false(1, numel(topicSpecs));

        for k = 1:numel(topicSpecs)
            spec = topicSpecs(k);
            [tsec, y, unit_str] = readTopicAsSecondsRobust(bag, spec.name, spec.type);
            if ~isempty(tsec)
                [tsec, idxu] = unique(tsec(:), 'stable');
                y = y(idxu);
                present(k) = true;
            end
            if verbose_time_unit_detection && ~isempty(tsec)
                fprintf("  %-24s : %s  [%d samples]\n", spec.name, unit_str, numel(tsec));
            end
            T_abs.(spec.key) = tsec;
            Y.(spec.key)     = y;
        end

        if ~any(present)
            warning("No requested topics in %s. Skipping.", bagDirs(i).name);
            continue;
        end

        firsts = [];
        for k = find(present)
            t = T_abs.(topicSpecs(k).key);
            firsts(end+1) = t(1);
        end
        bag_abs_t0 = min(firsts);

        T = struct();
        for k = 1:numel(topicSpecs)
            key = topicSpecs(k).key;
            t   = T_abs.(key);
            if isempty(t), T.(key) = []; else, T.(key) = t - bag_abs_t0; end
        end

        starts = []; ends = [];
        for k = find(present)
            t = T.(topicSpecs(k).key);
            starts(end+1) = t(1); 
            ends(end+1)   = t(end);
        end
        t0 = max(starts);
        t1 = min(ends);

        if ~(isfinite(t0) && isfinite(t1)) || t1 <= t0
            warning("No common overlap in %s. Skipping.", bagDirs(i).name);
            continue;
        end

        t_grid = t0:dT:t1;
        if numel(t_grid) > max_samples_safety
            warning("Grid in %s too large; increasing dT.", bagDirs(i).name);
            dT_adj = max(dT, (t1 - t0)/max_samples_safety);
            t_grid = t0:dT_adj:t1;
        end
        t_grid_abs = bag_abs_t0 + t_grid;

        S = struct();
        for k = 1:numel(topicSpecs)
            key = topicSpecs(k).key;
            typ = topicSpecs(k).type;
            t   = T.(key);
            y   = Y.(key);

            if isempty(t) || isempty(y)
                S.(key) = nan(numel(t_grid),1);
                continue;
            end

            if strcmp(typ, "bool")
                yi = interp1(t, double(y), t_grid, 'previous', 'extrap');
                S.(key) = double(yi ~= 0);
            else
                yi = interp1(t, y, t_grid, 'linear', 'extrap');
                S.(key) = yi;
            end
            S.(key) = S.(key)(:);
        end

        bagsync(end+1).folder    = bagFolder; %#ok<SAGROW>
        bagsync(end).bag_name    = bagDirs(i).name;
        bagsync(end).mode        = mode;
        bagsync(end).mode_name   = mode_name;
        bagsync(end).dT          = diff(t_grid(1:2));
        bagsync(end).t           = (t_grid - t_grid(1)).';
        bagsync(end).t_abs       = t_grid_abs(:);

        for k = 1:numel(topicSpecs)
            key = topicSpecs(k).key;
            bagsync(end).(key) = S.(key);
        end

        fprintf("  (%d/%d) %-38s | samples: %6d | window: %.2f–%.2f s\n", ...
            i, numel(bagDirs), bagDirs(i).name, numel(t_grid), t_grid(1), t_grid(end));
    end

    save(save_mat,'bagsync');
    allScenarioData{s} = bagsync;

    %% ---------------- Metrics for summary table ----------------
    N = numel(bagsync);
    mask = cell(1,N); tvec = cell(1,N);
    mx = cell(1,N); my = cell(1,N); m_all = cell(1,N);

    for i = 1:N
        mask{i} = bagsync(i).do_auto_nav(:) == 1;
        tvec{i} = (0:dT:(sum(mask{i})*dT - dT)).';

        mx{i} = calculateControllerMetrics(bagsync(i).x_set(mask{i}), bagsync(i).odom_x(mask{i}), tvec{i});
        my{i} = calculateControllerMetrics(bagsync(i).y_set(mask{i}), bagsync(i).odom_y(mask{i}), tvec{i});
        m_all{i} = calculateOverallMetrics(mx{i}, my{i});

        di = bagsync(i).driven_dist;
        idx = find(isfinite(di),1,'last');
        if isempty(idx), drivenDist = NaN; else, drivenDist = di(idx); end

        row = { ...
            scenario+1, ...
            char(bagsync(i).mode_name), ...
            drivenDist, ...
            m_all{i}.R_squared, ...
            m_all{i}.RMSE, ...
            m_all{i}.ISE, ...
            m_all{i}.IAE, ...
            m_all{i}.ITAE, ...
            m_all{i}.ITSE};
        summaryRows = [summaryRows; row]; 
    end
end

%% ===================== PLOT ALL 4 SCENARIOS IN ONE FIGURE =====================
figure(100); clf; set(gcf,"Position",[60 40 2500 1200]);

legend_handles = [];
legend_labels  = {};

for s = 1:numel(scenarios)
    bagsync = allScenarioData{s};
    waypoints = waypoints_all{s};

    ax = subplot(2,2,s); 
    hold(ax,'on');

    % Waypoints
    hWP = plot(ax, waypoints(:,1), waypoints(:,2), 'r.', 'MarkerSize', 32);
    
    % Waypoint numbering
    nLabel = label_counts(s);
    offs   = label_offsets{s};
    
    for k = 1:nLabel
        text(ax, ...
            waypoints(k,1) + offs(k,1), ...
            waypoints(k,2) + offs(k,2), ...
            sprintf('%d', k), ...
            'FontSize', 15, ...
            'FontWeight', 'bold', ...
            'Color', 'k', ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'middle');
    end

    % Trajectories
    nRuns = numel(bagsync);
    hTraj = gobjects(1,nRuns);
    dvals = nan(1,nRuns);

    for i = 1:nRuns
        xi = bagsync(i).odom_x(:);
        yi = bagsync(i).odom_y(:);
        ok = isfinite(xi) & isfinite(yi);
        hTraj(i) = plot(ax, xi(ok), yi(ok), Colors{1+mod(i-1,numel(Colors))}, 'LineWidth', 2);

        di = bagsync(i).driven_dist;
        idx = find(isfinite(di),1,'last');
        if ~isempty(idx), dvals(i) = di(idx); end
    end

    % Tolerance circles
    r  = 0.3; th = linspace(0,2*pi,200);
    hTol = gobjects(1,size(waypoints,1));
    for k = 1:size(waypoints,1)
        xc = waypoints(k,1) + r*cos(th);
        yc = waypoints(k,2) + r*sin(th);
        if k == 1
            hTol(k) = plot(ax, xc, yc, 'r--', 'LineWidth', 1.2);
        else
            hTol(k) = plot(ax, xc, yc, 'r--', 'LineWidth', 1.2, 'HandleVisibility','off');
        end
    end

    axis(ax,'equal');
    grid(ax,'on'); grid(ax,'minor');
    xlabel(ax,'X Position [m]','FontSize',label_fntsz);
    ylabel(ax,'Y Position [m]','FontSize',label_fntsz);
    set(ax,'FontSize',ticks_fntsz);

    % Title with driven distances
    title(ax, sprintf(['Scenario %d | Distances [m]: Terminal=%.2f, Nested=%.2f, Neuro=%.2f'], ...
        s, dvals(1), dvals(2), dvals(3)), 'FontSize', title_fntsz);

    % Legend only in first subplot, without driven distances
    if s == 1
        legend_handles = [hWP, hTraj(1:nRuns), hTol(1)];
        legend_labels  = [{'Waypoints'}, cellstr(string({bagsync.mode_name})), {'Waypoint tolerance (0.3 m)'}];
        legend(ax, legend_handles, legend_labels, 'Location','northwest', 'FontSize', legend_fntsz);
    end

    % Zoom inset
    kzoom   = zoom_wp_idx(s);
    cx      = waypoints(kzoom,1);
    cy      = waypoints(kzoom,2);
    zh      = zoom_half(s);

    rectangle(ax, 'Position', [cx-zh, cy-zh, 2*zh, 2*zh], ...
        'EdgeColor', 'k', 'LineWidth', 1.4);

    ax_in = axes('Position', localInsetPosition(ax, s), 'Units','normalized');
    hold(ax_in,'on'); box(ax_in,'on');

    for i = 1:nRuns
        xi = bagsync(i).odom_x(:);
        yi = bagsync(i).odom_y(:);
        ok = isfinite(xi) & isfinite(yi);
        plot(ax_in, xi(ok), yi(ok), Colors{1+mod(i-1,numel(Colors))}, 'LineWidth', 1.4, 'HitTest','off');
    end
    plot(ax_in, cx, cy, 'r.', 'MarkerSize', 24, 'HitTest','off');

    axis(ax_in,'equal');
    xlim(ax_in,[cx-zh, cx+zh]);
    ylim(ax_in,[cy-zh, cy+zh]);
    grid(ax_in,'on'); grid(ax_in,'minor');
    title(ax_in, sprintf('Waypoint %d', kzoom), 'FontSize', 12);
    set(ax_in,'FontSize',10);

    makeAxesDraggable(ax_in);
end

figName = 'real_world_results';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);

%% ===================== SUMMARY TABLE FOR ALL SCENARIOS =====================
summary_tbl = cell2table(summaryRows, ...
    'VariableNames', {'Scenario','Controller','DrivenDist_m','R2','RMSE','ISE','IAE','ITAE','ITSE'});

disp(summary_tbl);

figure('Name','Summary Metrics All Scenarios','NumberTitle','off','Position',[100 100 1100 420]);
uitable('Data', table2cell(summary_tbl), ...
        'ColumnName', summary_tbl.Properties.VariableNames, ...
        'RowName', [], ...
        'Position', [20 20 1060 380], ...
        'FontSize', 10);
figName = 'real_world_results_table';
savefig(gcf, [figName,'.fig']);

writetable(summary_tbl, "Real-World_AllScenarios_Metrics.csv");

%% ======================== Helpers ========================
function pos = localInsetPosition(axMain, s)
% fixed inset positions tuned for tiledlayout figure
    drawnow;
    p = axMain.Position;
    switch s
        case 1
            pos = [p(1)+0.58*p(3), p(2)+0.08*p(4), 0.32*p(3), 0.32*p(4)];
        case 2
            pos = [p(1)+0.58*p(3), p(2)+0.08*p(4), 0.32*p(3), 0.32*p(4)];
        case 3
            pos = [p(1)+0.58*p(3), p(2)+0.08*p(4), 0.32*p(3), 0.32*p(4)];
        case 4
            pos = [p(1)+0.58*p(3), p(2)+0.08*p(4), 0.32*p(3), 0.32*p(4)];
        otherwise
            pos = [p(1)+0.58*p(3), p(2)+0.08*p(4), 0.32*p(3), 0.32*p(4)];
    end
end

function makeAxesDraggable(ax)
    fig = ancestor(ax,'figure');
    ax.Units = 'normalized';
    set(ax, 'HitTest','on', 'PickableParts','all', 'ButtonDownFcn', @startDrag);
    try, set(allchild(ax), 'HitTest','off', 'PickableParts','none'); end
    function startDrag(~,~)
        startPt  = get(fig, 'CurrentPoint');
        startPos = ax.Position;
        oldUnits = fig.Units; fig.Units = 'pixels';
        figPos   = fig.Position;
        fig.Units = oldUnits;
        fig.WindowButtonMotionFcn = @dragging;
        fig.WindowButtonUpFcn     = @stopDrag;
        function dragging(~,~)
            curPt = get(fig,'CurrentPoint');
            delta = curPt - startPt;
            dx = delta(1) / figPos(3);
            dy = delta(2) / figPos(4);
            newPos = startPos + [dx dy 0 0];
            newPos(1) = max(0, min(1 - newPos(3), newPos(1)));
            newPos(2) = max(0, min(1 - newPos(4), newPos(2)));
            ax.Position = newPos;
        end
        function stopDrag(~,~)
            fig.WindowButtonMotionFcn = '';
            fig.WindowButtonUpFcn = '';
        end
    end
end

function [tsec, y, unit_str] = readTopicAsSecondsRobust(bag, topicName, kind)
    tsec = []; y = []; unit_str = "";
    try
        sel = bag.select(topicName);
    catch
        try
            sel = select(bag, "Topic", topicName);
        catch
            return;
        end
    end
    if height(sel.MessageList) == 0, return; end
    tcol = sel.MessageList.Time;
    if isdatetime(tcol)
        tsec = posixtime(tcol); unit_str = "datetime→sec";
    elseif isduration(tcol)
        tsec = seconds(tcol);   unit_str = "duration→sec";
    else
        tnum = double(tcol);
        [tsec, unit_str] = scaleTimeNumericToSeconds(tnum);
    end
    try
        msgs = readMessages(sel, "DataFormat", "struct");
    catch
        msgs = readMessages(sel);
    end
    y = zeros(numel(msgs),1);
    for k = 1:numel(msgs)
        m = msgs{k};
        v = getField(m, 'data', 'Data');
        if strcmp(kind, "bool")
            y(k) = double(logical(v));
        else
            y(k) = double(v);
        end
    end
end

function [tsec, unit_str] = scaleTimeNumericToSeconds(tnum)
    tmax = max(tnum);
    d = diff(tnum); dmed = median(d(isfinite(d) & d~=0));
    if tmax > 1e16 || dmed > 1e7
        tsec = tnum / 1e9; unit_str = "numeric ns→sec";
    elseif tmax > 1e13 || dmed > 1e4
        tsec = tnum / 1e6; unit_str = "numeric µs→sec";
    elseif tmax > 1e10 || dmed > 10
        tsec = tnum / 1e3; unit_str = "numeric ms→sec";
    else
        tsec = tnum;       unit_str = "numeric sec";
    end
end

function v = getField(s, lowerName, upperName)
    if isfield(s, lowerName), v = s.(lowerName); return; end
    if isfield(s, upperName), v = s.(upperName); return; end
    if isfield(s, 'value')
        if isfield(s.value, lowerName), v = s.value.(lowerName); return; end
        if isfield(s.value, upperName), v = s.value.(upperName); return; end
    end
    error("Message struct missing '%s'/'%s'.", lowerName, upperName);
end