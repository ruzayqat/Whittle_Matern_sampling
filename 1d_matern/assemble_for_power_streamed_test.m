clear all;



% L2 convergence test for assemble_for_power_streamed

% problem parameters (match bessel_problem_test_2 setup)
global max_s kappa

R = 10;
max_s = 0.5;
kappa = 1;


% quadrature parameters used by assembler
Q_ident_adj = 12;
Q_far = 10;

% exterior mesh extents
ex_left = -R - 100;
ex_right = R + 100;

% outer mesh control
N_out_scale = @(p) round(1.8.^p) + 300.*p;
mode_left = 'ratio'; val_left = 10;
mode_right = 'ratio'; val_right = 10;

is_s_const = true;
s = max_s; % scalar when is_s_const == true

% RHS and exact solution (use global-safe_rhs.m)
f = @safe_rhs;
u_exact = @(x) exp(-kappa .* abs(x));

% powers to test (interior mesh h = 2^{-power})
pmin = 3; pmax = 8;
p_list = pmin:pmax;
ncases = length(p_list);
errors = zeros(ncases,1);

for ii = 1:ncases
    power = p_list(ii);
    fprintf('Running power = %d\n', power);

    [x_interior, A_int, F_int] = assemble_for_power_streamed(power, -R, R, ex_left, ex_right, N_out_scale, ...
        mode_left, val_left, mode_right, val_right, s, kappa, f, Q_ident_adj, Q_far, is_s_const);

    % enforce homogeneous Dirichlet at endpoints: solve interior dofs (exclude first and last)
    n_nodes = length(x_interior);
    if n_nodes < 3
        error('Not enough interior nodes for solve at power=%d', power);
    end

    A_inner = A_int(2:n_nodes-1, 2:n_nodes-1);
    F_inner = full(F_int(2:n_nodes-1));
    U_inner = A_inner \ F_inner;
    U = zeros(n_nodes,1);
    U(2:n_nodes-1) = U_inner;

    % compute L2 error using provided helper
    errors(ii) = compute_l2_error(U, u_exact, x_interior);
end

% print convergence table
fprintf('\n  power    h (approx)    L2 Error        Rate\n');
for ii = 1:ncases
    power = p_list(ii);
    h = 2.^(-power);
    if ii == 1
        fprintf(' %5d   %8.2e   %12.4e    ----\n', power, h, errors(ii));
    else
        rate = log2(errors(ii-1)/errors(ii));
        fprintf(' %5d   %8.2e   %12.4e    %6.4f\n', power, h, errors(ii), rate);
    end
end

figure(2);
loglog(2.^(-p_list), errors, '-o');
xlabel('h (approx)'); ylabel('L2 error'); grid on;


function vals = safe_rhs(x)
  global max_s kappa;
  coef = 2^(max_s + 0.5) * kappa^(max_s + 0.5) / (sqrt(pi) * gamma(1-max_s));
  eps_x = 1e-12;
  xarr = x;
  % ensure vectorization and preserve shape
  s = size(xarr);
  xvec = xarr(:);
  xabs = max(abs(xvec), eps_x);
  nu_local = abs(0.5 - max_s);
  z = kappa .* xabs;
  vals_vec = coef .* besselk_modified(nu_local, z) .* (xabs.^(0.5 - max_s));
  vals = reshape(vals_vec, s);
end


% compute L2 error
 function error = compute_l2_error(u_numeric, u_exact, x_nodes)
    n_intervals = length(x_nodes)-1;
    error = 0.0;
    quad_order = 10;
    [ref_q, ref_w] = lgwt(quad_order, 0, 1);
    
    for i = 1 : n_intervals
      x_a = x_nodes(i);
      x_b = x_nodes(i+1);
      h = x_b - x_a;
      q_point = x_a+(h*ref_q);
      u_exact_at_q = u_exact(q_point);
      u_numeric_at_q = u_numeric(i)*(1.-ref_q) + u_numeric(i+1)*ref_q;
      diff_at_q = u_exact_at_q - u_numeric_at_q;
      cell_error = ((h * ref_w) .* (diff_at_q).^2);
      error = error + sum(cell_error);
    end
    error = sqrt(error);
 end