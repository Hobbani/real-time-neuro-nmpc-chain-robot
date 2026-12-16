function Check_Field_Fallback
% Author: Hobbani
% Replay the sliding-mode law on the synchronized Campaign 3 grid.
% The controller setpoint associated with a decision at k is logged at k+1.
% Keep transitions at the edge of a dwell when the fallback flag is set.
% The raw-message analysis for Figure 16 uses a different time base.

out = "WP03_2026-12-05";
files = dir(fullfile(out,"cache","sc*_auto_nav_ctrl5_*.mat"));
assert(numel(files) == 30, "Run Auto_Nav_Teacher_Preservation_WP03 first.");
results = table();
for i = 1:numel(files)
    data = load(fullfile(files(i).folder,files(i).name),"R");
    R = data.R;
    target = [R.wp_seg_step_x, R.wp_seg_step_y];
    delta = target - [R.odom_x, R.odom_y];
    theta = R.odom_theta;
    heading = angle(exp(1i*(atan2(delta(:,2),delta(:,1)) - theta)));
    e = [delta, heading];
    previous = [zeros(1,3); e(1:end-1,:)];
    changed = [true; any(diff(target) ~= 0,2)];
    previous(changed,:) = 0;
    sw = sign(2*e - previous);
    v = delta(:,1).*cos(theta) + delta(:,2).*sin(theta) + 0.1*(sw(:,1) + sw(:,2));
    v = max(-0.4,min(0.4,v));
    yaw = heading + 0.5*sw(:,3);
    commands = max(-0.4,min(0.4,[v - yaw*0.785/2, v + yaw*0.785/2]));
    logged = [R.left_ctrl_vel_set, R.right_ctrl_vel_set];
    mask = R.do_auto_nav ~= 0 & R.smc_fallback_active == 1;
    mask(end) = false;
    k = find(mask);
    error = max(abs(commands(k,:) - logged(k+1,:)),[],2);
    edges = diff([0; mask; 0]);
    lengths = find(edges == -1) - find(edges == 1);
    results = [results; table(string(R.bag_name),numel(k),sum(error <= 0.01), ...
        numel(lengths),sum(lengths <= 2), ...
        'VariableNames',{'Bag','Flagged','Within_001','Episodes','ShortEpisodes'})]; %#ok<AGROW>
end
writetable(results, fullfile(out,"fallback_replay.csv"));
fprintf("%d of %d flagged steps within 0.01 m/s on both chains (%.2f%%)\n", ...
    sum(results.Within_001),sum(results.Flagged),100*sum(results.Within_001)/sum(results.Flagged));
fprintf("%d episodes, %d lasting one or two steps\n", ...
    sum(results.Episodes),sum(results.ShortEpisodes));
end
