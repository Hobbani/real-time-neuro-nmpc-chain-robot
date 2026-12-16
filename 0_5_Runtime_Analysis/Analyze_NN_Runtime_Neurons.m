%% Analyze /nn_runtime per-neuron-count from ROS 2 bags (radbas variants).
% Author: Hobbani
% - finds bags: runtime_bags_neurons/neurons_XXX_YYYYMMDD_HHMMSS
% - loads /nn_runtime (Float64) and /neuron_num (optional)
% - computes mean, std, median, min, max, P95, P99 and N per neuron count
% - writes CSV and makes plots
%
% CALL: Analyze_NN_Runtime_Neurons

clc; close all;

%% ---------- CONFIG ----------
BAGS_ROOT      = "runtime_bags_neurons";
RUNTIME_TOPIC  = "/nn_runtime";    % Float64 (seconds)
NEURON_TOPIC   = "/neuron_num";    % Float64 (optional, helps recover N)
SAVE_CSV       = "nn_runtime_neurons_summary.csv";
VERBOSE_UNITS  = true;
title_fntsz = 18; legend_fntsz = 17; label_fntsz = 16; ticks_fntsz = 16;

%% ---------- DISCOVER BAGS ----------
if ~isfolder(BAGS_ROOT)
    error("Folder not found: %s", BAGS_ROOT);
end

bagDirs = dir(fullfile(BAGS_ROOT, "neurons_*"));
bagDirs = bagDirs([bagDirs.isdir]);

% Keep only folders that look like ROS 2 bags
bagPaths = {};
for i = 1:numel(bagDirs)
    p = fullfile(bagDirs(i).folder, bagDirs(i).name);
    if isfile(fullfile(p,"metadata.yaml")) || ~isempty(dir(fullfile(p,"*.db3")))
        bagPaths{end+1} = p; %#ok<AGROW>
    end
end

if isempty(bagPaths)
    error("No bag folders found in %s", BAGS_ROOT);
end

fprintf("Found %d bag folders.\n", numel(bagPaths));

%% ---------- PROCESS EACH BAG ----------
parseNFromName = @(name) tryParseNeuronsFromName(name); % neurons_(\d+)_...
rows = [];   % [neurons mean std median min max N]
samples = struct('n',{},'vals',{});  % keep raw per neuron count
rowi = 0;

for i = 1:numel(bagPaths)
    bagPath = bagPaths{i};
    [~, bagName] = fileparts(bagPath);
    n = parseNFromName(bagName);
    fprintf("  [READ] bag=%s  parsed_neurons=%s\n", bagPath, ternary(isempty(n),'(none)',sprintf('%03d',n)));

    % Open bag (dir or first .db3)
    bag = openBag(bagPath);
    if isempty(bag)
        warning("    [WARN] could not open bag, skipping.");
        continue;
    end

    % Load runtime topic as (t, y)
    [tR, yR, unitsR] = readTopicAsSecondsRobust(bag, resolveTopic(bag, RUNTIME_TOPIC), "float");
    if VERBOSE_UNITS && ~isempty(tR)
        fprintf("    %-16s : %s  [%d samples]\n", RUNTIME_TOPIC, unitsR, numel(tR));
    end
    if isempty(yR)
        warning("    [WARN] no /nn_runtime found in this bag, skipping.");
        continue;
    end

    % If neuron_num missing from folder name, try to recover from topic
    if isempty(n)
        nTopic = resolveTopic(bag, NEURON_TOPIC);
        if strlength(nTopic) > 0
            [~, nvals] = readTopicAsSecondsRobust(bag, nTopic, "float");
            if ~isempty(nvals)
                n = mode(round(nvals(isfinite(nvals))));
            end
        end
    end

    if isempty(n) || ~isfinite(n)
        warning("    [WARN] cannot figure out neuron_num for %s, skipping.", bagName);
        continue;
    end

    % Clean runtime values (seconds)
    vals = yR(:);
    vals = vals(isfinite(vals));
    if isempty(vals)
        warning("    [WARN] all runtime samples non-finite, skipping.");
        continue;
    end

    % Stats
    mu  = mean(vals, "omitnan");
    sd  = std(vals, 0, "omitnan");
    med = median(vals, "omitnan");
    mn  = min(vals);
    mx  = max(vals);
    N   = numel(vals);

    rowi = rowi + 1;
    rows(rowi,:) = [n, mu, sd, med, mn, mx, N]; %#ok<AGROW>
    samples(end+1).n = n; %#ok<AGROW>
    samples(end).vals = vals; %#ok<AGROW>
end

if isempty(rows)
    error("No valid /nn_runtime data found in the discovered bags.");
end

% Sort by neuron count
[~, order] = sort(rows(:,1));
rows    = rows(order,:);
samples = samples(order);

% Summary table
T = array2table(rows, "VariableNames", ["neurons","mean","std","median","min","max","N"]);
disp(T);
writetable(T, SAVE_CSV);
fprintf("\nSaved summary: %s\n", SAVE_CSV);

%% ---------- PLOTS ----------
% 1) Mean ± Std vs neuron count
figure('Name','Mean ± Std of nn\_runtime vs Neurons','Color','w');
errorbar(T.neurons, T.mean, T.std, 'o-','LineWidth',1.5,'MarkerSize',6);
grid on; xlabel('neuron\_num'); ylabel('/nn\_runtime [s] (mean ± std)');
title('Runtime vs. Neuron Count (mean ± std)');

% 2) Boxplot across neuron counts
figure('Name','Runtime Distribution per Neuron Count','Color','w');
allVals = []; grp = [];
for k = 1:numel(samples)
    allVals = [allVals; samples(k).vals(:)]; %#ok<AGROW>
    grp     = [grp; repmat(samples(k).n, numel(samples(k).vals), 1)]; %#ok<AGROW>
end
boxplot(allVals, grp, 'PlotStyle','traditional', 'Labels', string(unique(grp)));
grid on; xlabel('neuron\_num'); ylabel('/nn\_runtime [s]');
title('Runtime Distributions per Neuron Count');

% 3) Samples per neuron count
figure('Name','Samples per Neuron Count','Color','w');
bar(T.neurons, T.N);
grid on; xlabel('neuron\_num'); ylabel('N samples'); title('Message Count per Neuron Count');


%% ---------- Figure 7: Runtime vs Neuron Count (mean ± std in µs) ----------

% Data in microseconds
n      = T.neurons;
mu_us  = T.mean * 1e6;
sd_us  = T.std  * 1e6;

% Build a smooth band for ±1σ
x_band = [n; flipud(n)];
y_band = [mu_us - sd_us; flipud(mu_us + sd_us)];

fig = figure('Name','Runtime vs Neuron Count (µs)','Color','w','Position',[60 60 1550 900]);
hold on; box on; grid on; grid minor;

% Shaded ±1σ band (light fill)
hBand = fill(x_band, y_band, [0 0 0], 'FaceAlpha', 0.08, 'EdgeColor', 'none');

% Mean curve with markers
hMean = plot(n, mu_us, '-o', 'LineWidth', 2, 'MarkerSize', 8,...
            'MarkerFaceColor', 'r','MarkerEdgeColor', 'k');

% Error bars (mean ± std) for emphasis
hErr  = errorbar(n, mu_us, sd_us, 'LineStyle', 'none', 'LineWidth', 1.2, 'Color','b');

% Find row for 50 neurons
idx50 = find(n == 50, 1);
if ~isempty(idx50)
    mu50 = mu_us(idx50);
    sd50 = sd_us(idx50);

    % Build label string
    labelStr = sprintf('\\mu = %.1f µs,  \\sigma = %.1f µs', mu50, sd50);

    text(50, mu50 + sd50*1.5, labelStr, ...
    'FontSize', 14, ...
    'FontWeight','bold', ...
    'HorizontalAlignment','center', ...
    'BackgroundColor','w', ...   % fill color
    'EdgeColor','k', ...         % edge color (black border)
    'LineWidth',1.2, ...         % thickness of the edge
    'Margin',4);                 % padding inside the box
end

% Labels / title (no topic names, just meaning)
xlabel('Number of Neurons', 'FontSize', label_fntsz);
ylabel('Runtime [\mus]',     'FontSize', label_fntsz);
title('Runtime vs. Neuron Count (mean \pm std)', 'FontSize', title_fntsz);

% Legend
legend([hMean, hErr, hBand], {'Mean', 'Std (error bars)', '\pm1\sigma band'}, ...
       'Location','best', 'FontSize', legend_fntsz);

% Axis & ticks
set(gca, 'FontSize', ticks_fntsz);
xlim([min(n) max(n)]);
xticks(n);  % show every tested neuron count

% Optional: export for paper
% exportgraphics(fig, 'runtime_vs_neurons_us.png', 'Resolution', 600);

%% ---------- Figure 7: Runtime statistics vs Neuron Count (µs) ----------
% Percentiles and maximum over the raw inference times.

% Data in microseconds
n      = T.neurons;
mu_us  = T.mean   * 1e6;
sd_us  = T.std    * 1e6;
med_us = T.median * 1e6;
min_us = T.min    * 1e6;
max_us = T.max    * 1e6;

% Compute percentile statistics from raw samples
p95_us = zeros(numel(samples),1);
p99_us = zeros(numel(samples),1);

for k = 1:numel(samples)
    vals_us   = samples(k).vals(:) * 1e6;
    p95_us(k) = prctile(vals_us,95);
    p99_us(k) = prctile(vals_us,99);
end

% Add percentiles to table and CSV
T.p95 = p95_us / 1e6;   % seconds
T.p99 = p99_us / 1e6;   % seconds
writetable(T, SAVE_CSV);

% Build ±1σ band
x_band = [n; flipud(n)];
y_band = [mu_us - sd_us; flipud(mu_us + sd_us)];

fig = figure('Name','Runtime Statistics vs Neuron Count', ...
             'Color','w', ...
             'Position',[60 60 2600 800]);

%% ---- Subplot 1: Mean ± standard deviation ----
subplot(1,2,1);
hold on; box on; grid on; grid minor;

hBand = fill(x_band, y_band, [0 0 0], ...
    'FaceAlpha', 0.08, ...
    'EdgeColor', 'none');

hMean = plot(n, mu_us, '-o', ...
    'LineWidth', 2, ...
    'MarkerSize', 8, ...
    'MarkerFaceColor', 'r', ...
    'MarkerEdgeColor', 'k');

hErr = errorbar(n, mu_us, sd_us, ...
    'LineStyle', 'none', ...
    'LineWidth', 1.2, ...
    'Color','b');

idx50 = find(n == 50, 1);
if ~isempty(idx50)
    labelStr = sprintf('\\mu = %.1f \\mus,  \\sigma = %.1f \\mus', ...
                       mu_us(idx50), sd_us(idx50));

    text(50, mu_us(idx50) + sd_us(idx50)*2, labelStr, ...
        'FontSize', 14, ...
        'FontWeight','bold', ...
        'HorizontalAlignment','center', ...
        'BackgroundColor','w', ...
        'EdgeColor','k', ...
        'LineWidth',1.2, ...
        'Margin',4);
end

xlabel('Number of Neurons', 'FontSize', label_fntsz);
ylabel('Runtime [\mus]', 'FontSize', label_fntsz);
title('Runtime vs. Neuron Count: Mean and Standard Deviation', ...
      'FontSize', title_fntsz);

legend([hMean, hErr, hBand], ...
       {'Mean', 'Std. dev. error bars', '\pm1\sigma band'}, ...
       'Location','best', ...
       'FontSize', legend_fntsz);

set(gca, 'FontSize', ticks_fntsz);
xlim([min(n) max(n)]); xticks(n);

%% ---- Subplot 2: Percentile and worst-case runtime ----
subplot(1,2,2);
hold on; box on; grid on; grid minor;

hMed = plot(n, med_us, '-o', ...
    'LineWidth', 2, ...
    'MarkerSize', 7, ...
    'MarkerFaceColor','w');

hP95 = plot(n, p95_us, '-s', ...
    'LineWidth', 2, ...
    'MarkerSize', 7, ...
    'MarkerFaceColor','w');

hP99 = plot(n, p99_us, '-d', ...
    'LineWidth', 2, ...
    'MarkerSize', 7, ...
    'MarkerFaceColor','w');

hMax = plot(n, max_us, '-^', ...
    'LineWidth', 2, ...
    'MarkerSize', 7, ...
    'MarkerFaceColor','w');

if ~isempty(idx50)
    labelStr2 = sprintf('50 neurons: p95 = %.1f \\mus, p99 = %.1f \\mus, max = %.1f \\mus', ...
                        p95_us(idx50), p99_us(idx50), max_us(idx50));

    text(50, max_us(idx50)-max_us(idx50)*-0.5, labelStr2, ...
        'FontSize', 13, ...
        'FontWeight','bold', ...
        'HorizontalAlignment','center', ...
        'BackgroundColor','w', ...
        'EdgeColor','k', ...
        'LineWidth',1.2, ...
        'Margin',4);
end

xlabel('Number of Neurons', 'FontSize', label_fntsz);
ylabel('Runtime [\mus]', 'FontSize', label_fntsz);
title('Percentile and Worst-Case Runtime Statistics', ...
      'FontSize', title_fntsz);

legend([hMed, hP95, hP99, hMax], ...
       {'Median', '95th percentile', '99th percentile', 'Maximum observed'}, ...
       'Location','best', ...
       'FontSize', legend_fntsz);

set(gca, 'FontSize', ticks_fntsz);
xlim([min(n) max(n)]); xticks(n);

% Export for paper
exportgraphics(fig, 'runtime_vs_neurons_us_with_percentiles.png', 'Resolution', 600);

%% =================== HELPERS ===================

function bag = openBag(bagFolder)
% Try directory; if that fails, open first .db3
bag = [];
try
    bag = ros2bagreader(bagFolder);
catch
    db3 = dir(fullfile(bagFolder, "*.db3"));
    if ~isempty(db3)
        try
            bag = ros2bagreader(fullfile(db3(1).folder, db3(1).name));
        catch
            bag = [];
        end
    end
end
end

function topicResolved = resolveTopic(bag, preferred)
% Resolve a preferred name to the actual topic present in the bag.
names = getTopicNames(bag);
if isempty(names)
    topicResolved = "";
    return;
end
pref = string(preferred);
alts = unique([pref, strip(pref,'left','/'), "/" + strip(pref,'left','/')]);

% exact
for a = alts
    if any(names == a), topicResolved = a; return; end
end
% case-insensitive exact
for a = alts
    idx = find(strcmpi(names, a), 1);
    if ~isempty(idx), topicResolved = names(idx); return; end
end
% endsWith (handles namespaces)
for a = alts
    idx = find(endsWith(names, a, 'IgnoreCase', true), 1);
    if ~isempty(idx), topicResolved = names(idx); return; end
end
topicResolved = "";
end

function names = getTopicNames(bag)
% Robust topic-name discovery (row-names or columns)
tbl = bag.AvailableTopics;
names = string(tbl.Properties.RowNames);
if ~isempty(names), return; end
vars = tbl.Properties.VariableNames;
for cand = ["TopicName","Topic","name","topic","topicname"]
    if ismember(cand, vars)
        t = string(tbl.(cand));
        if ~isempty(t), names = t; return; end
    end
end
hit = find(contains(vars,'topic','IgnoreCase',true), 1, 'first');
if ~isempty(hit)
    names = string(tbl.(vars{hit}));
else
    names = strings(0,1);
end
end

function n = tryParseNeuronsFromName(name)
% Extract neuron count from names like 'neurons_010_20250919_161200'
n = [];
tok = regexp(name, 'neurons_(\d+)_', 'tokens', 'once');
if ~isempty(tok)
    v = str2double(tok{1});
    if isfinite(v), n = v; end
else
    v = sscanf(name, 'neurons_%d');
    if ~isempty(v), n = v; end
end
end

function [tsec, y, unit_str] = readTopicAsSecondsRobust(bag, topicName, kind)
% Read one topic using selection + readMessages (or readTimetable when available).
% Returns:
%   tsec     absolute seconds (double, ascending)
%   y        double vector (bool->0/1)
%   unit_str string describing detected time units

tsec = []; y = []; unit_str = "";
if strlength(topicName) == 0, return; end

% Create selection (compatible with old/new APIs)
sel = [];
try
    sel = select(bag, "Topic", string(topicName));
catch
    try
        sel = select(bag, 'Topic', char(topicName));
    catch
        try
            sel = bag.select(topicName);
        catch
            return;
        end
    end
end
if height(sel.MessageList) == 0, return; end

% Timestamps column
tcol = sel.MessageList.Time;
if isdatetime(tcol)
    tsec = posixtime(tcol); unit_str = "datetime→sec";
elseif isduration(tcol)
    tsec = seconds(tcol);   unit_str = "duration→sec";
else
    tnum = double(tcol);
    [tsec, unit_str] = scaleTimeNumericToSeconds(tnum);
end

% Messages: try struct format, then default
msgs = [];
try
    msgs = readMessages(sel, "DataFormat", "struct");
catch
    try
        msgs = readMessages(sel);
    catch
        msgs = {};
    end
end
if isempty(msgs), return; end

% Values
y = zeros(numel(msgs),1);
for i = 1:numel(msgs)
    m = msgs{i};
    v = getField(m, 'data', 'Data');
    if strcmp(kind, "bool")
        y(i) = double(logical(v));
    else
        y(i) = double(v);
    end
end

% Ensure ascending + unique times
[tsec, idx] = unique(tsec(:), 'stable');
y = y(idx);
end

function [tsec, unit_str] = scaleTimeNumericToSeconds(tnum)
% Convert numeric epoch stamps to seconds. Handles ns/us/ms/sec.
tmax = max(tnum);
d    = diff(tnum);
dmed = median(d(isfinite(d) & d~=0));
if tmax > 1e16 || dmed > 1e7
    tsec = tnum / 1e9;  unit_str = "numeric ns→sec";
elseif tmax > 1e13 || dmed > 1e4
    tsec = tnum / 1e6;  unit_str = "numeric µs→sec";
elseif tmax > 1e10 || dmed > 10
    tsec = tnum / 1e3;  unit_str = "numeric ms→sec";
else
    tsec = tnum;        unit_str = "numeric sec";
end
end

function v = getField(s, lowerName, upperName)
% Get s.data or s.Data (or s.value.data / s.value.Data)
if isstruct(s)
    if isfield(s, lowerName), v = s.(lowerName); return; end
    if isfield(s, upperName), v = s.(upperName); return; end
    if isfield(s, 'value')
        if isfield(s.value, lowerName), v = s.value.(lowerName); return; end
        if isfield(s.value, upperName), v = s.value.(upperName); return; end
    end
else
    try, v = s.(lowerName); return; end %#ok<TRYNC>
    try, v = s.(upperName); return; end %#ok<TRYNC>
end
error("Message struct missing '%s'/'%s'.", lowerName, upperName);
end

function out = ternary(cond, a, b)
if cond, out = a; else, out = b; end
end
