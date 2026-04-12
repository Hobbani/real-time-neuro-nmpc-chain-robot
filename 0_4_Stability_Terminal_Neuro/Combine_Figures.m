%% Combine figure for paper
% Author: Hobbani
% Date: 01.04.2026
clear; clc; close all;

%% ===================== FILES =====================
fileA = 'terminal_trainbr_data.fig';                      
fileB = 'terminal_nested_neuro_nmpc_simulation_data.fig'; 

%% ===================== OPEN FIGURES =====================
figA = openfig(fileA, 'invisible');
figB = openfig(fileB, 'invisible');

%% ===================== GET PLOTTING AXES ONLY =====================
axA = findall(figA, 'Type', 'axes');
axB = findall(figB, 'Type', 'axes');

axA = axA(arrayfun(@isNormalAxes, axA));
axB = axB(arrayfun(@isNormalAxes, axB));

axA = sortAxesByPosition(axA);  
axB = sortAxesByPosition(axB);

if numel(axA) < 3
    error('Figure A does not contain 3 normal plotting axes.');
end
if numel(axB) < 6
    error('Figure B does not contain 6 normal plotting axes.');
end

% Take top row of B
axB_row1 = axB(1:3);

%% ===================== CREATE TARGET FIGURE =====================
newFig = figure(20); clf(newFig);
set(newFig, 'Color', 'w', 'Position', [50 50 2500 1200]);
pos = cell(1,6);
pos{1} = [0.055 0.57 0.255 0.35];
pos{2} = [0.365 0.57 0.255 0.35];
pos{3} = [0.675 0.57 0.255 0.35];
pos{4} = [0.055 0.08 0.255 0.35];
pos{5} = [0.365 0.08 0.255 0.35];
pos{6} = [0.675 0.08 0.255 0.35];
copiedAxes = gobjects(1,6);

%% ===================== COPY AXES =====================
srcAxes = [axA(:); axB_row1(:)];

for k = 1:6
    copiedAxes(k) = copyobj(srcAxes(k), newFig);
    set(copiedAxes(k), 'Units', 'normalized', 'Position', pos{k});
end

%% ===================== RECREATE LEGENDS =====================
for k = 1:6
    recreateLegendFromSource(srcAxes(k), copiedAxes(k));
end

%% ===================== FORCE TOP ROW PLOTS 2 AND 3 TO LOOK SQUARE =====================
makeAxesSquare(copiedAxes(2));
makeAxesSquare(copiedAxes(3));

%% ===================== BOTTOM-LEFT: REMOVE TRAINING REGION BOX =====================
ax4 = copiedAxes(4);
delete(findobj(ax4, 'Type', 'rectangle'));
hp = findobj(ax4, 'Type', 'patch');
for i = 1:numel(hp)
    try
        ls = hp(i).LineStyle;
    catch
        ls = 'none';
    end
    try
        fc = hp(i).FaceColor;
    catch
        fc = [];
    end

    isGray = isnumeric(fc) && numel(fc)==3 && norm(fc-[0.8 0.8 0.8]) < 0.5;
    isDashed = ischar(ls) && strcmp(ls,'--');

    if isGray || isDashed
        delete(hp(i));
    end
end

hl = findobj(ax4, 'Type', 'line', 'LineStyle', '--');
for i = 1:numel(hl)
    try
        xd = hl(i).XData;
        yd = hl(i).YData;
        if isempty(xd) || isempty(yd)
            continue;
        end
        if range(xd) < 1e-10 || range(yd) < 1e-10
            delete(hl(i));
        end
    catch
    end
end

box(ax4, 'off');

%% ===================== KEEP LEGENDS ABOVE AXES =====================
lgds = findall(newFig, 'Type', 'Legend');
for i = 1:numel(lgds)
    uistack(lgds(i), 'top');
end

%% ===================== CLOSE ORIGINALS =====================
close(figA);
close(figB);
figName = 'comparison_terminal_neuro_nmpc';
savefig(gcf, [figName,'.fig']);
exportgraphics(gcf, [figName,'.png'], 'Resolution', 600);
disp('Combined figure created.');

%% ===================== LOCAL FUNCTIONS =====================

function tf = isNormalAxes(ax)
    tf = true;
    try
        if ~strcmp(ax.Type, 'axes')
            tf = false;
            return;
        end
    catch
        tf = false;
        return;
    end
    try
        tg = lower(ax.Tag);
        if contains(tg, 'legend') || contains(tg, 'colorbar')
            tf = false;
            return;
        end
    catch
    end
    try
        if isempty(allchild(ax))
            tf = false;
            return;
        end
    catch
    end
end

function axSorted = sortAxesByPosition(ax)
    pos = zeros(numel(ax),4);
    for i = 1:numel(ax)
        pos(i,:) = ax(i).Position;
    end
    [~, idx] = sortrows([-pos(:,2), pos(:,1)], [1 2]);
    axSorted = ax(idx);
end

function recreateLegendFromSource(oldAx, newAx)
    delete(findall(newAx.Parent, 'Type', 'Legend', 'UserData', newAx));
    oldLeg = getLegendHandle(oldAx);
    if isempty(oldLeg) || ~isvalid(oldLeg)
        return;
    end
    oldStrings = oldLeg.String;
    if isempty(oldStrings)
        return;
    end
    if ischar(oldStrings)
        oldStrings = {oldStrings};
    end
    newChildren = flipud(allchild(newAx));
    valid = newChildren(arrayfun(@isLegendable, newChildren));

    if isempty(valid)
        return;
    end
    withNames = gobjects(0);
    names = {};
    for i = 1:numel(valid)
        try
            dn = valid(i).DisplayName;
            if ischar(dn) && ~isempty(strtrim(dn))
                withNames(end+1,1) = valid(i); 
                names{end+1,1} = dn; 
            end
        catch
        end
    end
    try
        if ~isempty(withNames)
            lgd = legend(newAx, withNames, names);
        else
            n = min(numel(valid), numel(oldStrings));
            lgd = legend(newAx, valid(1:n), oldStrings(1:n));
        end
    catch
        return;
    end
    lgd.UserData = newAx;
    try, lgd.FontSize = oldLeg.FontSize; end
    try, lgd.FontName = oldLeg.FontName; end
    try, lgd.Interpreter = oldLeg.Interpreter; end
    try, lgd.Box = oldLeg.Box; end
    try, lgd.Orientation = oldLeg.Orientation; end
    try, lgd.NumColumns = oldLeg.NumColumns; end
    try
        loc = oldLeg.Location;
        if contains(lower(loc), 'outside') || strcmpi(loc, 'none')
            lgd.Location = 'northeast';
        else
            lgd.Location = loc;
        end
    catch
        lgd.Location = 'northeast';
    end
end

function lgd = getLegendHandle(ax)
    lgd = [];
    fig = ancestor(ax, 'figure');
    allLgds = findall(fig, 'Type', 'Legend');

    for i = 1:numel(allLgds)
        try
            if isequal(allLgds(i).Axes, ax)
                lgd = allLgds(i);
                return;
            end
        catch
        end
    end
end

function tf = isLegendable(h)
    tf = false;
    try
        typ = lower(h.Type);
    catch
        return;
    end
    allowed = {'line','scatter','bar','area','stairs','stem','patch','histogram','contour'};
    if ~any(strcmp(typ, allowed))
        return;
    end

    try
        ann = h.Annotation;
        legInfo = ann.LegendInformation;
        if strcmpi(legInfo.IconDisplayStyle, 'off')
            return;
        end
    catch
    end

    tf = true;
end

function makeAxesSquare(ax)
    ax.Units = 'normalized';
    p = ax.Position; 
    side = min(p(3), p(4));
    cx = p(1) + p(3)/2;
    cy = p(2) + p(4)/2;
    newPos = [cx - side/2, cy - side/2, side, side];
    ax.Position = newPos;
    try
        ax.PlotBoxAspectRatio = [1 1 1];
    catch
    end
    try
        axis(ax, 'square');
    catch
    end
end