function metrics = calculateControllerMetrics(refTrajectory, drivenTrajectory, timeVector)
    % Calculate the metrics to assess controller performance
    
    % Ensure refTrajectory and drivenTrajectory have the same length
    assert(length(refTrajectory) == length(drivenTrajectory), ...
        'Reference and driven trajectories must have the same length');
    
    % Ensure timeVector matches the length of trajectories
    assert(length(timeVector) == length(refTrajectory), ...
        'Time vector must match the length of the trajectories');
    
    % Replace zeros in reference trajectory with a small non-zero value
    refTrajectory(refTrajectory == 0) = eps;
    
    % Calculate Error
    error = refTrajectory - drivenTrajectory;
    
    % Calculate the mean of the reference trajectory
    meanRef = mean(refTrajectory);

    % Calculate R-squared
    ssTotal = sum((refTrajectory - meanRef).^2);  % Total sum of squares
    ssRes = sum((refTrajectory - drivenTrajectory).^2);  % Residual sum of squares
    R_squared = (1 - (ssRes / ssTotal))*100;

    % Root Mean Square Error (RMSE)
    RMSE = sqrt(mean(error.^2));

    % Integral of Squared Error (ISE)
    ISE = trapz(timeVector, error.^2);

    % Integral of Absolute Error (IAE)
    IAE = trapz(timeVector, abs(error));

    % Integral of Time-weighted Absolute Error (ITAE)
    ITAE = trapz(timeVector, timeVector .* abs(error));

    % Integral of Time-weighted Squared Error (ITSE)
    ITSE = trapz(timeVector, timeVector .* error.^2);
    
    % Store metrics in a structure
    metrics = struct();
    metrics.R_squared = R_squared;
    metrics.RMSE = RMSE;
    metrics.ISE = ISE;
    metrics.IAE = IAE;
    metrics.ITAE = ITAE;
    metrics.ITSE = ITSE;
end
