% modified besslel function to handle small and large arguments
function values = besselk_modified(nu, z)
    tol_small = 1e-6; % threshold for small-argument asymptotic
    tol_large = 50000;   % threshold for large-argument asymptotic (avoids underflow)
    
    values = zeros(size(z));
    
    small_idx = (z <= tol_small);
    large_idx = (z >= tol_large);
    normal_idx = ~small_idx & ~large_idx;
    
    % For normal arguments: use exact besselk
    if any(normal_idx)
        values(normal_idx) = besselk(nu, z(normal_idx));
    end
    
    % For small arguments: K_nu(z) ~ 2^(nu-1) * Gamma(nu) * z^(-nu)
    if any(small_idx)
        K_approx = 2.^(nu - 1) .* gamma(nu) .* (z(small_idx).^(-nu));
        values(small_idx) = K_approx;
        
        % Handle exact zero distance (singular point)
        zero_idx = small_idx & (z == 0);
        if any(zero_idx)
            values(zero_idx) = Inf;
        end
    end
    
    % For large arguments: K_nu(z) ~ sqrt(pi/(2*z)) * exp(-z)
    if any(large_idx)
        K_asymp_large = sqrt(pi ./ (2 .* z(large_idx))) .* exp(-z(large_idx));
        values(large_idx) = K_asymp_large;
    end
end