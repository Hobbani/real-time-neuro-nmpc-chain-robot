%% WP08/WP09: executed fallback and waypoint segmentation on the robot (field runs of 5 Dec 2026)
% Author: Hobbani
% Figure 16 of the revised manuscript (replaces the offline monitor replay of the 29 Nov runs).
%
%   (a) executed fallback share eta_fb per Neuro-NMPC run and scenario (6 runs each); the open
%       diamonds give the share that the heading monitor rejected offline in the 29 Nov runs,
%       where the network drove alone (wp08_field_replay.py, monitor_replay.csv)
%   (b) share of control steps with the fallback active over the heading error to the active
%       target, and the share of steps whose network input is not covered by the training data
%   (c) Scenario 5, first run: path, waypoints, sub-goals of the segmentation and fallback steps
%
% Input: ../0_11_Supervision/WP09_field_steps.csv, written by wp09_field.py
%        (one row per control step outside the goal circle, Neuro-NMPC runs only).
% Output: Fig_Field_Fallback_WP08.{fig,png,pdf} in Field_WP08_2026-12-05/
% Run from 0_8_Real_World_Tests. No toolbox needed (boxchart: R2020a+).

clear; clc; close all;

steps_csv  = fullfile("..", "0_11_Supervision", "WP09_field_steps.csv");
out_folder = "Field_WP08_2026-12-05";
if ~exist(out_folder, "dir"), mkdir(out_folder); end

title_fntsz = 18; legend_fntsz = 15; label_fntsz = 16; ticks_fntsz = 16;
cNeuro = [0 0 0]; cFb = [0.85 0.10 0.10]; cUnc = [0.45 0.45 0.45]; cSub = [0.80 0.00 0.80];

% heading thresholds of the monitor (Sec. 3.4): theta_min = 5 deg, theta_bar from Lemma 1
dT = 0.1; v_max = 0.4; wheel_sep = 0.785; tol_rel = 0.1; theta_min = deg2rad(5);
theta_bar = max(theta_min + dT*2*v_max/wheel_sep, dT*2*v_max/wheel_sep/(1 - tol_rel));

% offline monitor rejection share of Neuro-NMPC in the 29 Nov runs (network alone, Scen. 1-4)
M = readtable("monitor_replay.csv", "TextType", "string");
M = M(M.ctrl == "Neuro", :);
assert(isequal(sort(M.sc), repelem((1:4)',5)), "Expected five November runs per scenario.");
pred_29nov = accumarray(M.sc, M.demand, [], @mean).';

S = readtable(steps_csv, "TextType", "string");
S.fallback = S.fallback ~= 0; S.covered = S.covered ~= 0;
runs = unique(S.run, "stable");
nsc  = max(S.scenario);

% per run: executed fallback share
R = table();
for i = 1:numel(runs)
    k = S.run == runs(i);
    R = [R; table(S.scenario(find(k, 1)), runs(i), 100*mean(S.fallback(k)), ...
        'VariableNames', {'scenario','run','fb_pct'})]; %#ok<AGROW>
end

f  = figure("Color", "w", "Units", "centimeters", "Position", [2 2 42 13.5]);
tl = tiledlayout(f, 1, 7, "TileSpacing", "compact", "Padding", "compact");

%% (a) executed fallback share per run
ax = nexttile(tl, [1 2]); hold(ax, "on");
for sc = 1:nsc
    y = R.fb_pct(R.scenario == sc);
    boxchart(ax, sc*ones(size(y)), y, "BoxWidth", 0.35, "BoxFaceColor", cNeuro, "BoxFaceAlpha", 0.15, ...
        "WhiskerLineColor", cNeuro, "MarkerStyle", "none", "LineWidth", 1, "HandleVisibility", "off");
    scatter(ax, sc + linspace(-0.1, 0.1, numel(y)).', y, 55, cNeuro, "filled", "MarkerEdgeColor", "w", ...
        "LineWidth", 0.6, "HandleVisibility", "off");
end
hE = plot(ax, nan, nan, "o", "Color", cNeuro, "MarkerFaceColor", cNeuro, "MarkerSize", 9);
hP = plot(ax, 1:numel(pred_29nov), pred_29nov, "d", "Color", cFb, "LineWidth", 1.8, "MarkerSize", 12);
set(ax, "XTick", 1:nsc, "FontSize", ticks_fntsz);
xlim(ax, [0.4 nsc + 0.6]); ylim(ax, [0 70]); grid(ax, "on"); box(ax, "on");
set(ax, "YMinorGrid", "on", "YMinorTick", "on");
xlabel(ax, "Scenario", "FontSize", label_fntsz);
ylabel(ax, "Control steps with fallback [%]", "FontSize", label_fntsz);
title(ax, "(a) Executed fallback share", "FontSize", title_fntsz, "FontWeight", "normal");
legend(ax, [hE hP], ["Executed, Campaign 3 (6 runs each)", "Monitor offline, Campaign 2 (network only)"], ...
    "Location", "northoutside", "FontSize", legend_fntsz, "Box", "off");

%% (b) fallback and uncovered input over the heading error
ax = nexttile(tl, [1 2]); hold(ax, "on"); grid(ax, "on"); box(ax, "on");
edges = 0:0.025:0.5; ctr = edges(1:end-1) + diff(edges)/2;
ae = abs(S.e_theta);
rate_fb = nan(size(ctr)); rate_unc = nan(size(ctr));
for b = 1:numel(ctr)
    m = ae >= edges(b) & ae < edges(b+1);
    if nnz(m) >= 50
        rate_fb(b)  = 100*mean(S.fallback(m));
        rate_unc(b) = 100*mean(~S.covered(m));
    end
end
plot(ax, ctr, rate_fb, "-o", "Color", cFb, "LineWidth", 2, "MarkerFaceColor", cFb, "MarkerSize", 6, ...
    "DisplayName", "Fallback active");
plot(ax, ctr, rate_unc, "--s", "Color", cUnc, "LineWidth", 1.8, "MarkerFaceColor", "w", "MarkerSize", 6, ...
    "DisplayName", "Input not covered");
xline(ax, theta_min, "--", "\theta_{min}", "Color", [0.4 0.4 0.4], "LineWidth", 1.5, "FontSize", label_fntsz, ...
    "LabelOrientation", "horizontal", "LabelVerticalAlignment", "middle", "HandleVisibility", "off");
xline(ax, theta_bar, "--", "$\bar{\theta}$", "Interpreter", "latex", "Color", [0.8 0 0], "LineWidth", 1.5, ...
    "FontSize", label_fntsz + 4, "LabelOrientation", "horizontal", "LabelVerticalAlignment", "bottom", ...
    "HandleVisibility", "off");
xlim(ax, [0 0.5]); ylim(ax, [0 105]);
set(ax, "FontSize", ticks_fntsz);
xlabel(ax, "|e_\theta| [rad]", "FontSize", label_fntsz);
ylabel(ax, "Control steps [%]", "FontSize", label_fntsz);
title(ax, "(b) Fallback vs. heading error", "FontSize", title_fntsz, "FontWeight", "normal");
legend(ax, "Location", "northoutside", "Orientation", "horizontal", "FontSize", legend_fntsz, "Box", "off");

%% (c) Scenario 5, first run: segmentation and fallback on the path
ax = nexttile(tl, [1 3]); hold(ax, "on"); grid(ax, "on"); box(ax, "on"); axis(ax, "equal");
r5 = runs(find(startsWith(runs, "sc4_"), 1));
T  = S(S.run == r5, :);
W  = unique([T.x_wp T.y_wp], "rows", "stable");
W  = [0 0; W];
% targets held for at least 5 steps (x and y arrive on separate topics: drop mixed transients)
Gt = [T.x_target T.y_target];
chg = [true; any(diff(Gt) ~= 0, 2)]; id = cumsum(chg);
len = accumarray(id, 1); keep = len(id) >= 5;
G  = unique(Gt(keep, :), "rows", "stable");
sub = G(~ismember(round(G, 2), round(W, 2), "rows"), :);
W  = W(ismember(round(W, 2), round([0 0; G], 2), "rows") | (1:size(W,1)).' == 1, :);
% path: split into continuous pieces (the goal circles are not in the table)
brk = [0; find(diff(T.t) > 0.15); height(T)];
for j = 1:numel(brk) - 1
    ii = brk(j) + 1:brk(j+1);
    plot(ax, T.x(ii), T.y(ii), "-", "Color", cNeuro, "LineWidth", 1.6, "HandleVisibility", "off");
end
hPath = plot(ax, nan, nan, "-", "Color", cNeuro, "LineWidth", 1.6);
hFb   = plot(ax, T.x(T.fallback), T.y(T.fallback), ".", "Color", cFb, "MarkerSize", 18);
plot(ax, W(:,1), W(:,2), ":", "Color", [0.5 0.5 0.5], "LineWidth", 1, "HandleVisibility", "off");
th = linspace(0, 2*pi, 60);
for j = 1:size(W, 1)
    plot(ax, W(j,1) + 0.3*cos(th), W(j,2) + 0.3*sin(th), "-", "Color", [0 0.45 0.74], "LineWidth", 1, ...
        "HandleVisibility", "off");
end
hW   = plot(ax, W(:,1), W(:,2), "o", "Color", [0 0.45 0.74], "MarkerFaceColor", [0 0.45 0.74], "MarkerSize", 7);
hSub = plot(ax, sub(:,1), sub(:,2), "d", "Color", cSub, "MarkerFaceColor", cSub, "MarkerSize", 9);
set(ax, "FontSize", ticks_fntsz);
xlim(ax, [-8 29]); ylim(ax, [-8 9.5]);
xlabel(ax, "x [m]", "FontSize", label_fntsz);
ylabel(ax, "y [m]", "FontSize", label_fntsz);
title(ax, "(c) Scenario 5: legs up to 27 m", "FontSize", title_fntsz, "FontWeight", "normal");
legend(ax, [hPath hFb hW hSub], ["Neuro-NMPC", "Fallback active", "Waypoint", "Sub-goal (d_{max} = 20 m)"], ...
    "Location", "northoutside", "NumColumns", 2, "FontSize", legend_fntsz, "Box", "off");

base = fullfile(out_folder, "Fig_Field_Fallback_WP08");
savefig(f, base + ".fig");
exportgraphics(f, base + ".png", "Resolution", 600);
exportgraphics(f, base + ".pdf", "ContentType", "vector");

% numbers for the text
fprintf("Executed fallback share per scenario (mean +/- SD over runs):\n");
for sc = 1:nsc
    y = R.fb_pct(R.scenario == sc);
    fprintf("  Scen. %d: %.1f +/- %.1f %% (%d runs)\n", sc, mean(y), std(y), numel(y));
end
fprintf("Fallback below 0.05 rad: %.2f %%, above 0.1 rad: %.1f %%\n", ...
    100*mean(S.fallback(ae < 0.05)), 100*mean(S.fallback(ae > 0.1)));
fprintf("Sub-goals in %s: %d\n", r5, size(sub, 1));
