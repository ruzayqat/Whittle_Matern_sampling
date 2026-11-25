% function values = bessel_kernel(X, Y)
%     global max_s;
%     global kappa; % Example kappa value, can be modified as needed
%     coe = max_s * 2^(0.5 - max_s) * kappa^(0.5 + max_s) / (sqrt(pi) * gamma(1-max_s));
%     abs_diff = abs(X - Y);
%     norm_values = sqrt(abs_diff.^2);
%     values = coe * besselk(0.5 + max_s, kappa * norm_values) ./ (norm_values.^(0.5 + max_s));
%  end

 function values = bessel_kernel(X, Y)
    global max_s;
    global kappa;
    nu = 0.5 + max_s;
    %
    % Choose coefficient so Bessel small-z limit matches the Riesz prefactor:
    % coe_b * 2^(nu-1) * Gamma(nu) * kappa^(-nu) = coe_riesz
    % which simplifies to: coe_b = s * 2^(s-1/2) * kappa^nu / (sqrt(pi) * gamma(1-s))
    coe = max_s * 2.^(max_s - 0.5) .* kappa.^nu ./ (sqrt(pi) .* gamma(1 - max_s));
    
    abs_diff = abs(X - Y);
    norm_values = sqrt(abs_diff.^2);
    z = kappa .* norm_values;
    
    values = zeros(size(z));
    tol_small = 1e-7; % threshold for small-argument asymptotic
    tol_large = 100000;   % threshold for large-argument asymptotic (avoids underflow)
    
    small_idx = (z <= tol_small);
    large_idx = (z >= tol_large);
    normal_idx = ~small_idx & ~large_idx;
    
    % For normal arguments: use exact besselk
    if any(normal_idx)
        values(normal_idx) = coe .* besselk(nu, z(normal_idx)) ./ (norm_values(normal_idx).^nu);
    end
    
    % For small arguments: K_nu(z) ~ 2^(nu-1) * Gamma(nu) * z^(-nu)
    if any(small_idx)
        K_approx = 2.^(nu - 1) .* gamma(nu) .* (z(small_idx).^(-nu));
        values(small_idx) = coe .* K_approx ./ (norm_values(small_idx).^nu);
        
        % Handle exact zero distance (singular point)
        zero_idx = small_idx & (norm_values == 0);
        if any(zero_idx)
            values(zero_idx) = Inf;
        end
    end
    
    % For large arguments: K_nu(z) ~ sqrt(pi/(2*z)) * exp(-z)
    if any(large_idx)
        K_asymp_large = sqrt(pi ./ (2 .* z(large_idx))) .* exp(-z(large_idx));
        values(large_idx) = coe .* K_asymp_large ./ (norm_values(large_idx).^nu);
    end
 end