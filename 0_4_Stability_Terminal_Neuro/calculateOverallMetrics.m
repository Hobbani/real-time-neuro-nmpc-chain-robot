function metrics = calculateOverallMetrics(x_Metric, y_Metric)
% Author: Hobbani

    % Store metrics in a structure
    metrics             = struct();
%     metrics.R_squared   = sqrt(x_Metric.R_squared^2+y_Metric.R_squared^2);
%     metrics.RMSE        = sqrt(x_Metric.RMSE^2+y_Metric.RMSE^2);
%     metrics.ISE         = sqrt(x_Metric.ISE^2+y_Metric.ISE^2);
%     metrics.IAE         = sqrt(x_Metric.IAE^2+y_Metric.IAE^2);
%     metrics.ITAE        = sqrt(x_Metric.ITAE^2+y_Metric.ITAE^2);
%     metrics.ITSE        = sqrt(x_Metric.ITSE^2+y_Metric.ITSE^2);
    metrics.R_squared   = 0.5*(x_Metric.R_squared+y_Metric.R_squared);
    metrics.RMSE        = 0.5*(x_Metric.RMSE+y_Metric.RMSE);
    metrics.ISE         = 0.5*(x_Metric.ISE+y_Metric.ISE);
    metrics.IAE         = 0.5*(x_Metric.IAE+y_Metric.IAE);
    metrics.ITAE        = 0.5*(x_Metric.ITAE+y_Metric.ITAE);
    metrics.ITSE        = 0.5*(x_Metric.ITSE+y_Metric.ITSE);
end
