
clear;
close all;
t1 = tic;
% Parameters
% Parameters
Q_far = 7;         % quadrature order for far interactions
Q_ident = 8;       % quadrature order for identical elements (Duffy transform)
Q_adj = 7;         % quadrature order for adjacent elements (Duffy transform)
s = 0.2;
is_s_const = 1; %if s is constant 1 otherwise 0
min_pow = 4;
max_pow = 9;   % coarse meshes to compare to
powers_to_run = (min_pow:1:max_pow)';
left_p = -1;
right_p = 1; % interior domain = [left_p, right_p]
d = 1; %only d= 1 allowed
kappa = 1.0e-9; 
%set seed
rng(100);

%saving files need export_fig package
if ~exist('export_fig-master', 'dir')
    url = 'https://github.com/altmany/export_fig/archive/refs/heads/master.zip';
    outfilename = websave([pwd,'/export_fig-master'],url);
    unzip('export_fig-master.zip')
end
addpath([pwd,'/export_fig-master'])

% Evaluate and f(x)
f = @(x) ones(size(x));  % Right-hand side 
u_exact = @(x) 2^(-2*s) * gamma(1/2)/(gamma(1+s)*gamma(0.5+s)) * max(0,(right_p^2 - x.^2).^s);


U_l = cell(max_pow-min_pow+1,1);
x_int = cell(max_pow-min_pow+1,1);
A_int = cell(max_pow-min_pow+1,1);
F_int = cell(max_pow-min_pow+1,1);
F_exact_int = cell(max_pow-min_pow+1,1);
M_int = cell(max_pow-min_pow+1,1);

%%
for power = min_pow:max_pow
    i = power-min_pow+1;
    [x_int{i}, A_int{i},  F_int{i}, M_int{i}] = assemble_for_power_streamed( ...
    power, left_p, right_p, s, kappa, f, Q_ident, Q_adj, Q_far, is_s_const);
    
    
    U_l{i} = full(A_int{i}\F_int{i});
    
    fprintf('Max |u| = %0.8e , max U_exact = %0.8e\n', max(abs(U_l{i})), u_exact(0))
end

%%
l2_errors = zeros(max_pow-min_pow,1);

for power = min_pow:max_pow
    i = power-min_pow+1;
    if power < max_pow
        P_f_power = interp_matrix(x_int{i+1}, x_int{i});
        U_f_c = P_f_power * U_l{i};
    else
        U_f_c = U_l{i};
    end
    if i > 1
        D = U_l{i} - U_f_c_prev;
        MD = M_int{i} * D; %last M_int is the M for the finest level (max_pow)
        l2_errors(i-1) = sqrt(sum(D .* MD, 1));
    end
    U_f_c_prev = U_f_c;
end
y_1 = log2(l2_errors);
p_k = y_1(1:end-1)-y_1(2:end);
fprintf('p_k (L2 mass-weighted) -------\n')
disp(p_k)


fprintf('Mean (p_k(end-2:end) = %.4f\n', mean(p_k(end-2:end)))
fprintf('p_k(end) = %.4f\n', p_k(end))
if ~is_s_const
    mean_s = integral(s, left_p, right_p)/(right_p-left_p);
    fprintf('2*Mean(s) - 0.5 = %.4f\n', 2*mean_s-0.5)
else
    mean_s = s;
end

% -------------------------
% Step 3: plot convergence
% -------------------------

%%
% Inputs assumed to exist:
%   U_final      : cell array, U_final{l} = FEM solution at level l
%   x_interior   : cell array, x_interior{l} = interior nodes at level l
%   u_exact      : function handle, exact solution
%   min_pow, max_pow

start_lev = min_pow;
nLevels = max_pow - start_lev + 1;
L2_error = zeros(nLevels,1);
h_vals   = zeros(nLevels,1);


qorder = 20;   % Gauss order (safe for smooth u_exact)
idx = 1;
for l = start_lev:max_pow
    i = l-min_pow + 1;
    x = x_int{i}(:);   % interior nodes
    U = U_l{i}(:);      % FEM coefficients

    h_vals(idx) = 2^(-l);

    n = length(x);
    err2 = 0;

    % Loop over elements
    parfor e = 1:(n-1)

        x0 = x(e);
        x1 = x(e+1);
        h  = x1 - x0;

        % Gauss quadrature on [x0, x1]
        [q, w] = lgwt(qorder, x0, x1);

        % Linear basis on element
        t = (q - x0) / h;
        Phi = [1 - t, t];

        % FEM solution at quad points
        uh = Phi * U([e, e+1]);

        % Exact solution at quad points
        uex = u_exact(q);

        % Accumulate error
        err2 = err2 + sum( w .* (uex - uh).^2 );
    end

    L2_error(idx) = sqrt(err2);
    idx = idx + 1;
end
% --- prepare figure display settings ---
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
set(0,'defaultfigurecolor',[1 1 1]);
figure;
loglog(h_vals, L2_error, 'o-', 'LineWidth', 1.5);
grid on;
xlabel('$h_\ell$');
ylabel('$\|u - u_h\|_{L^2(\Omega)}$');
title('$L^2$ FEM convergence');


rates = diff(log(L2_error)) ./ diff(log(h_vals));
disp('Observed L2 convergence rates:');
disp(rates);

P = polyfit(log(h_vals), log(L2_error), 1);
p_est = P(1);

fprintf('Estimated global L2 convergence rate: p = %.4f\n', p_est);
%%
fprintf('U_exact(0) = %.8E,  below are U_l(0)\n', u_exact(0))
for i = 1:max_pow-min_pow+1
    fprintf('%.8E\n', max(abs(U_l{i})));
end
    

%%

k = max_pow-min_pow+1;
% Assume U is (N+1)-by-k, cond_nums is 1-by-k or k-by-1
x_plot = x_int;
U_l_plot = U_l;
for i = 1:k
    x_plot{i} = [-1, x_plot{i}, 1];
    U_l_plot{i} = [0; U_l{i}; 0];
end

colors = lines(k);         % Get k distinguishable colors
% Set up the figure
figure('Units', 'normalized', 'Position', [0.1, 0.3, 0.5, 0.65]);

for i = 1:k
    plot(x_plot{i}, U_l_plot{i}, 'Color', colors(i,:), 'LineWidth', 2, ...
        'DisplayName', sprintf('$N = %d$', length(x_int{i}) ));
    hold on;
end
plot(x_plot{end}, u_exact(x_plot{end}), 'Color', 'k', 'LineWidth', 1, 'DisplayName', 'Exact')
ax = gca;                 
ax.FontSize = 22;
xlabel('x','FontSize', 25);
ylabel('Solution', 'FontSize', 25);
title(sprintf('s = %.2f -- Solution curves for different N', s), 'FontSize', 25);
legend('show', 'Interpreter', 'latex', 'FontSize', 16);
grid on;
hold off;
export_fig(sprintf('Figures/determinstic_rhs_s=%.2f.pdf', s), '-pdf', '-painters')

fprintf("Time needed: %.4f seconds \n", toc(t1))


%% -------------------------
function [x_interior, A_int,  F_int, M_int] = assemble_for_power_streamed( ...
    power, left_p, right_p, ...
    s, kappa, f, Q_ident, Q_adj, Q_far, is_s_const)

% ASSEMBLE_FOR_POWER_STREAMED
% Streamed, memory-friendly assembler (no arrayfun anywhere).
% Inputs:
%  - s (scalars or function handles).
%  - is_s_const indicates whether s is constant (true/false).
% Outputs:
%  - x_interior, A_int, M_int (interior nodes and matrices)

    
    
    N = 2^power * (right_p - left_p);
    
    h_in = 1/N;
    x_nodes = (left_p : h_in : right_p);
    N = length(x_nodes) - 1;
    Nnodes = N + 1;

    % -------------------------
    % Determine s_bar for templates (need some representative)
    % -------------------------
    if is_s_const
       %s_bar = s;
       s_bar = s;
    else
        %s_bar = max(s(x_nodes));
        s_bar = max(s(x_nodes));
    end



    % -------------------------
    % Precompute baseline quadrature & phi for K and M 
    % -------------------------
    elem_q_base   = cell(N,1);
    elem_w_base   = cell(N,1);
    elem_phi_base = cell(N,1);

    parfor e = 1:N
        x0 = x_nodes(e); x1 = x_nodes(e+1);
        [qb, wb] = lgwt(Q_adj, x0, x1);
        Phib = zeros(length(qb),2);
        for qq = 1:length(qb)
            Phib(qq,:) = phi_linear(qb(qq), x0, x1, left_p, right_p).';
        end
        elem_q_base{e} = qb(:);
        elem_w_base{e} = wb(:);
        elem_phi_base{e} = Phib;
    end

    % -------------------------
    % Local K and element RHS F_local
    % -------------------------
    K_local = cell(N,1);
    F_local = cell(N,1);  % Local force vectors (2 x 1)
    M_local = cell(N,1);
    for e = 1:N
        q   = elem_q_base{e};    % n_q x 1
        w   = elem_w_base{e};    % n_q x 1
        Phi = elem_phi_base{e};  % n_q x 2

        Ke = zeros(2,2);
        Fe = zeros(2,1);
        Me = zeros(2,2);

        if is_s_const
            svals = s * ones(size(q));
        else
            svals = s(q(:));
        end
        temp = kappa.^(2 .* svals);         % n_q x 1

        % evaluate f at quad points (expect f to accept vector input)
        %fq = f(q(:), s, kappa);                       % n_q x 1
        fq = f(q(:));
        for qq = 1:length(w)
            p = Phi(qq,:)';                 % 2 x 1
            % mass-like contribution for K (weighted by temp)
            tmp = w(qq) * (p * p');        % 2 x 2
            Ke = Ke + temp(qq) * tmp;
            Me = Me + tmp;
            % element RHS contribution: integrate f * phi over element
            Fe = Fe + w(qq) * fq(qq) * p;  % 2 x 1
        end

        K_local{e} = Ke;
        F_local{e} = Fe;
        M_local{e} = Me;
    end

    % -------------------------
    % Assemble K and F (sparse) using element contributions
    % -------------------------
    % allocate element-wise containers
    K_rows_e = zeros(4, N); K_cols_e = zeros(4, N); K_vals_e = zeros(4, N);
    F_rows_e = zeros(2, N); F_vals_e = zeros(2, N);
    M_rows_e = zeros(4, N); M_cols_e = zeros(4, N); M_vals_e = zeros(4, N);
    parfor e = 1:N
        Ke = K_local{e};
        Fe = F_local{e};
        Me = M_local{e};

        g1 = e; g2 = e+1;
        % K assembly entries (same pattern as you used)
        K_rows_e(:,e) = [g1; g1; g2; g2];
        K_cols_e(:,e) = [g1; g2; g1; g2];
        K_vals_e(:,e) = [Ke(1,1); Ke(1,2); Ke(2,1); Ke(2,2)];

        M_rows_e(:,e) = [g1; g1; g2; g2];
        M_cols_e(:,e) = [g1; g2; g1; g2];
        M_vals_e(:,e) = [Me(1,1); Me(1,2); Me(2,1); Me(2,2)];
        
        % F assembly entries (two rows per element)
        F_rows_e(:,e) = [g1; g2];
        F_vals_e(:,e) = [Fe(1); Fe(2)];
    end

    % flatten and build sparse K (unchanged)
    K_rows = K_rows_e(:); K_cols = K_cols_e(:); K_vals = K_vals_e(:);
    clear K_rows_e K_cols_e K_vals_e;
    K = sparse(K_rows, K_cols, K_vals, Nnodes, Nnodes);

   % flatten and build global F vector
    F_rows = F_rows_e(:);
    F_vals = F_vals_e(:);
    clear F_rows_e F_vals_e;

    M_rows = M_rows_e(:); M_cols = M_cols_e(:); M_vals = M_vals_e(:);
    clear M_rows_e M_cols_e M_vals_e;
    M = sparse(M_rows, M_cols, M_vals, Nnodes, Nnodes);
    
    F = sparse(F_rows, ones(size(F_rows)), F_vals, Nnodes, 1);

%    K = zeros(N+1, N+1);
%    M = zeros(N+1, N+1);
%    [q, w] = lgwt(Q_adj, 0, 1);  % Use Q_adj for local K/M assembly
%    ref_values = [1 - q, q];
%    
%    for i = 1:N
%      hi = x_nodes(i+1) - x_nodes(i);
%      X = x_nodes(i) + hi * q;
%      W = w * hi;
%      if is_s_const
%          s_values = s;
%      else
%         s_values = s(X);
%      end
% 
%      cell_K = zeros(2, 2);
%      cell_M = zeros(2, 2);
%      for ii = 1:2
%        for jj = 1:2
%          phi_ii = ref_values(:, ii);
%          phi_jj = ref_values(:, jj);
%          
%          integrand2 = phi_ii .* phi_jj .* W;
%          integrand1 = integrand2 .* (kappa .^(2*s_values));
%          cell_K(ii, jj) = sum(integrand1);
%          cell_M(ii, jj) = sum(integrand2);
%        end
%      end
%      K([i,i+1], [i,i+1]) = K([i,i+1], [i,i+1]) + cell_K;
%      M([i,i+1], [i,i+1]) = M([i,i+1], [i,i+1]) + cell_M;
%    end
%    
%    F = zeros(N+1, 1);
%    for i = 1 : N
%      x_a = x_nodes(i);
%      x_b = x_nodes(i+1);
%      h = x_b - x_a;
%      q_point = x_a+(h*q);
%      f_at_q = f(q_point);
%      cell_rhs = ((h * w) .* ref_values) .* f_at_q;
% 
%      F(i:i+1) = F(i:i+1) + sum(cell_rhs)';
%    end
%     

    fprintf('Power = %d-- done creating F and K\n', power);

    % -------------------------
    % -------------------------
    if is_s_const
        s_func = @(x) s;
    end

    
    % Assembling S
    %% Assembling S (Interior)
    S_interior = assemble_nonlocal_stiffness_final(x_nodes, s_func, s_bar, kappa, ...
            Q_ident, Q_adj, Q_far, left_p, right_p);
    
    %% Assembling S_exterior (Complement)
    % Use higher quadrature order to handle singularity at boundary elements
    S_exterior = complement_assembling(@complement_bessel_kernel, x_nodes, right_p, s, kappa, Q_far);

%     % -------------------------
%     % Merge triplets in chunks and build S
%     % -------------------------
%     chunk = 500;
%     ncell = numel(trip_rows);
%     S = sparse(Nnodes, Nnodes);
%     ki = 1;
%     while ki <= ncell
%         kend = min(ncell, ki + chunk - 1);
%         rows_chunk = vertcat(trip_rows{ki:kend});
%         cols_chunk = vertcat(trip_cols{ki:kend});
%         vals_chunk = vertcat(trip_vals{ki:kend});
%         if ~isempty(rows_chunk)
%             S = S + sparse(rows_chunk, cols_chunk, vals_chunk, Nnodes, Nnodes);
%         end
%         for ii = ki:kend
%             trip_rows{ii} = []; trip_cols{ii} = []; trip_vals{ii} = [];
%         end
%         ki = kend + 1;
%         fprintf('Merged chunk ending at cell %d / %d. nnz(S) = %d\n', kend, ncell, nnz(S));
%     end

% -------------------------
% Restrict to interior and return
% -------------------------

A = K + S_interior + 2*S_exterior;

interior_idx = find(x_nodes > left_p & x_nodes < right_p);
A_int = A(interior_idx, interior_idx);
x_interior = x_nodes(interior_idx);
F_int = F(interior_idx);
M_int = M(interior_idx, interior_idx);
end

function S = assemble_nonlocal_stiffness_final(x_nodes, s_func, sbar, kappa, ...
            nq_ident, nq_adj, nq_far, left_p, right_p)
% ASSEMBLE_NONLOCAL_STIFFNESS_FINAL Assemble stiffness matrix A following the user's notes.
%
% Inputs:
%   x_nodes  : vector of node coordinates length nNodes
%   s_func   : function handle s = s_func(x) (vectorized)
%   kappa    : scalar > 0
%   nq_ident : quadrature order for identical elements (Duffy)
%   nq_adj   : quadrature order for adjacent elements (Duffy)
%   nq_far   : quadrature order for far integrals
%   sbar     : overline{s}. If omitted, computed as max s(x_nodes)
% Output:
%   S : sparse symmetric matrix (nNodes x nNodes)

tol_r = 1e-15;

nNodes = numel(x_nodes);
Ne = nNodes - 1;
h = diff(x_nodes);   % element lengths vector


% =========================================================================
% QUADRATURE SETUP
% =========================================================================

% --- Far-case quadrature (tensor-product Gauss-Legendre on [0,1]^2) ---
[x01_far, w01_far] = gaussLegendre(nq_far);
[Xg, Yg] = meshgrid(x01_far, x01_far);
Wg = (w01_far(:) * w01_far(:)')';
Xg = Xg(:); Yg = Yg(:); Wg = Wg(:);

% --- Identical element quadrature (Duffy on [0,1]^2 for ZETA and T) ---
[zeta_ident, wz_ident] = gaussLegendre(nq_ident);
[ZETA_ident, T_ident] = meshgrid(zeta_ident, zeta_ident);
ZETA_ident = ZETA_ident(:); T_ident = T_ident(:);
Wz_ident = (wz_ident(:) * wz_ident(:)')'; Wz_ident = Wz_ident(:);

% --- Adjacent element quadrature (Duffy on [0,1]^2 for ZETA and ETA) ---
[zeta_adj, wz_adj] = gaussLegendre(nq_adj);
[ZETA_adj, ETA_adj] = meshgrid(zeta_adj, zeta_adj);
ZETA_adj = ZETA_adj(:); ETA_adj = ETA_adj(:);
Wz_adj = (wz_adj(:) * wz_adj(:)')'; Wz_adj = Wz_adj(:);


% prepare storage
Icells = cell(Ne,1); Jcells = cell(Ne,1); Vcells = cell(Ne,1);

% parfor over element e (upper-triangle only)
parfor e = 1:Ne
    localI = zeros(0,1); localJ = zeros(0,1); localV = zeros(0,1);
    xe0 = x_nodes(e); he = h(e); xe1 = x_nodes(e+1);
    elem_i_interior = (xe1 >= left_p) && (xe0 <= right_p); % inclusive
    for f = e:Ne
        xf0 = x_nodes(f); hf = h(f); xf1 = x_nodes(f+1);
        elem_j_interior = (xf1 >= left_p) && (xf0 <= right_p);
        
        % skip if both elements entirely outside interior skip
        if (~elem_i_interior) && (~elem_j_interior)
            continue; %pass these elements
        end
        
        %if both elements inside the interior
        if elem_i_interior && elem_j_interior
            % choose case
            if e == f
                % Use identical element quadrature
                B = 0.5 * local_identical(xe0, he, s_func, sbar, kappa, ...
                                          ZETA_ident, T_ident, Wz_ident, tol_r); %2x2
                %there is 0.5 factor because at the end we have S=S+S'
                [Ii, Jj, Vv] = block_to_triplets(B, [e, e+1]); 
            elseif abs(e-f) == 1
                % Use adjacent element quadrature
                B = local_adjacent(xe0, he, xf0, hf, s_func, sbar, kappa, ...
                                   ZETA_adj, ETA_adj, Wz_adj, tol_r); %4x4
                
                [Ii, Jj, Vv] = block_to_triplets(B, [e, e+1, f, f+1]); %This [e,e+1,e+1,e+2]
            else
                B = local_far(xe0, he, xf0, hf, s_func, kappa, Xg, Yg, Wg, tol_r); %4x4
                
                [Ii, Jj, Vv] = block_to_triplets(B, [e, e+1, f, f+1]);
            end

            % append to local lists
            if ~isempty(Ii)
                localI = [localI; Ii]; 
                localJ = [localJ; Jj]; 
                localV = [localV; Vv]; 
            end
        end
        
        %if only one element in the interior and the other is in the exterior
        % if only one element is interior
        if (elem_i_interior && ~elem_j_interior) || (~elem_i_interior && elem_j_interior)

            % only far interaction is allowed
            if elem_i_interior
                % interior = e, exterior = f
                B = local_far_one_sided(xe0, he, xf0, hf, ...
                                        s_func, kappa, ...
                                        Xg, Yg, Wg, tol_r, true);
                [Ii, Jj, Vv] = block_to_triplets(B, [e, e+1]);
            else
                % interior = f, exterior = e
                B = local_far_one_sided(xe0, he, xf0, hf, ...
                                        s_func, kappa, ...
                                        Xg, Yg, Wg, tol_r, false);
                [Ii, Jj, Vv] = block_to_triplets(B, [f, f+1]);
            end

            if ~isempty(Ii)
                localI = [localI; Ii];
                localJ = [localJ; Jj];
                localV = [localV; Vv];
            end
        end

        
    end
    Icells{e} = localI; Jcells{e} = localJ; Vcells{e} = localV;
end

% The above part gives the same result as of this:
% concatenate triplets from parfor
Iall = vertcat(Icells{:});
Jall = vertcat(Jcells{:});
Vall = vertcat(Vcells{:});

% assemble upper-triangle-only sparse matrix
S = sparse(Iall, Jall, Vall, nNodes, nNodes); 
S = S + S';

end

%% Helper: convert a local cell matrix + local dof list -> triplet vectors (ALL entries)
function [Ivec, Jvec, Vvec] = block_to_triplets(cell_matrix, dofs)
% Merge duplicated DOFs, then return ALL triplets (full matrix)
% This ensures S + S' correctly doubles values (matching system_inner's A + A' behavior)
% cell_matrix : m x m local matrix (m small, e.g. 4)
% dofs        : 1 x m list of global DOF indices (may contain duplicates)
%
% Output:
%   Ivec,Jvec,Vvec are column vectors ready to append to Icells/Jcells/Vcells

    % Ensure row vector
    dofs = dofs(:).';
    m = numel(dofs);
    % Map to unique DOFs preserving order
    [uniq_dofs, ~, ic] = unique(dofs, 'stable'); % uniq_dofs = unique list, ic maps original -> index in uniq
    mu = numel(uniq_dofs);

    % Merge cell_matrix into an mu x mu matrix
    M = zeros(mu, mu);
    for p = 1:m
        ip = ic(p);
        for q = 1:m
            jq = ic(q);
            M(ip, jq) = M(ip, jq) + cell_matrix(p, q);
        end
    end

    % Extract ALL triplets (full matrix, both upper and lower triangle)
    idx_i = []; idx_j = []; vals = [];
    for a = 1:mu
        for b = 1:mu  % ALL entries
            val = M(a,b);
            if val ~= 0
                idx_i(end+1,1) = uniq_dofs(a);
                idx_j(end+1,1) = uniq_dofs(b); 
                vals(end+1,1)  = val;           
            end
        end
    end

    Ivec = idx_i; Jvec = idx_j; Vvec = vals;
end

%%%%%%% --- Local element integrators: identical / adjacent / far --- %%%%%%%

function Block = local_identical(xe0, he, s_func, sbar, kappa, ZETA, T, Wz, tol_r)
% LOCAL_IDENTICAL: 2x2 local block for identical element using Duffy transformation.
% 
% This version uses analytically combined exponents to avoid numerical issues when s→1.
% Instead of computing DELA·DELB = ±ζ^{2p1}·t^{2p2} explicitly and multiplying by 
% the dangerous prefactor t^{exp_t} (which → -∞ as s→1), we combine them:
%   exp_z_combined = exp_z + 2p1 = 2(sbar-beta)/(3-2sbar)
%   exp_t_combined = exp_t + 2p2 = 2(sbar-beta)/(2-2sbar)
% For constant s, these exponents are exactly 0, giving stable integration.

% Duffy mapping exponents
p1 = 1/(3 - 2*sbar);
p2 = 1/(2 - 2*sbar);

% Reference coordinates for Duffy transform
% xhat = ZETA^p1, yhat = ZETA^p1 * (1 - T^p2)
% xhat - yhat = ZETA^p1 * T^p2 (used for r calculation)
xhat = ZETA.^p1;
yhat = ZETA.^p1 .* (1 - T.^p2);

% Handle numerical stability for (1 - T^p2) when p2 is very large (s close to 1)
% When p2 > 50 (i.e., sbar > 0.99), T^p2 ≈ 0 for T < 1, so (1 - T^p2) ≈ 1
if p2 > 50
    one_minus_Tp2 = ones(size(T));
    one_minus_Tp2(T >= 1 - 1e-14) = 0;  % T=1 gives T^p2=1
else
    one_minus_Tp2 = 1 - T.^p2;
end
yhat = ZETA.^p1 .* one_minus_Tp2;

% === Triangle 1: x > y ===
x_phys = xe0 + he * xhat;
y_phys = xe0 + he * yhat;


% For very large p2, T^p2 → 0 for T < 1
if p2 > 50
    Tp2 = zeros(size(T));
    Tp2(T >= 1 - 1e-14) = 1;
else
    Tp2 = T.^p2;
end
xdiff_ref = ZETA.^p1 .* Tp2;
r = he .* xdiff_ref;
r(r < tol_r) = tol_r;

% Evaluate Phi and beta
[Phi, beta] = eval_Phi_and_beta(x_phys, y_phys, r, s_func, kappa);

% =========================================================================
% STABLE COMBINED EXPONENTS
% Original: DELA·DELB = ±ζ^{2p1}·t^{2p2}, prefactor has ζ^{exp_z}·t^{exp_t}
% Combined: ζ^{exp_z_comb}·t^{exp_t_comb} where exponents are:
%   exp_z_comb = exp_z + 2p1 = 2(sbar-beta)/(3-2sbar)
%   exp_t_comb = exp_t + 2p2 = 2(sbar-beta)/(2-2sbar)
% For constant s = sbar = beta, these are EXACTLY 0!
% =========================================================================
exp_z_comb = 2*(sbar - beta) ./ (3 - 2*sbar);
exp_t_comb = 2*(sbar - beta) ./ (2 - 2*sbar);

% Base prefactor (scalar part)
base_pref = 1 / ((3 - 2*sbar) * (2 - 2*sbar));

% Combined prefactor with stable exponents
% Note: h^{1-2beta} remains as before
pref_comb = base_pref .* (ZETA.^exp_z_comb) .* (T.^exp_t_comb) .* (he.^(1-2*beta));

% Handle edge cases for combined exponents when sbar ≈ beta
% When exp_z_comb ≈ 0 and exp_t_comb ≈ 0, use limit: ZETA^0 = 1, T^0 = 1
small_exp_mask = (abs(exp_z_comb) < 1e-12) & (abs(exp_t_comb) < 1e-12);
if any(small_exp_mask(:))
    pref_comb(small_exp_mask) = base_pref .* (he.^(1-2*beta(small_exp_mask)));
end

Wtotal = Wz .* pref_comb;

% === Triangle 2: y > x (swapped coordinates) ===
x_phys_sw = xe0 + he * yhat;
y_phys_sw = xe0 + he * xhat;

r_sw = he .* xdiff_ref;  % same |xhat - yhat|
r_sw(r_sw < tol_r) = tol_r;

[Phi_sw, beta_sw] = eval_Phi_and_beta(x_phys_sw, y_phys_sw, r_sw, s_func, kappa);

% Combined exponents for swapped triangle
exp_z_comb_sw = 2*(sbar - beta_sw) ./ (3 - 2*sbar);
exp_t_comb_sw = 2*(sbar - beta_sw) ./ (2 - 2*sbar);

pref_comb_sw = base_pref .* (ZETA.^exp_z_comb_sw) .* (T.^exp_t_comb_sw) .* (he.^(1-2*beta_sw));

small_exp_mask_sw = (abs(exp_z_comb_sw) < 1e-12) & (abs(exp_t_comb_sw) < 1e-12);
if any(small_exp_mask_sw(:))
    pref_comb_sw(small_exp_mask_sw) = base_pref .* (he.^(1-2*beta_sw(small_exp_mask_sw)));
end

Wtotal_sw = Wz .* pref_comb_sw;

% =========================================================================
% SIGN PATTERN for DELA·DELB
% Since we factored out ζ^{2p1}·t^{2p2}, only the sign remains:
%   (a,b) = (1,1): DELA·DELB = (-ζ^p1·t^p2)·(-ζ^p1·t^p2) = +ζ^{2p1}·t^{2p2} → sign = +1
%   (a,b) = (1,2): DELA·DELB = (-ζ^p1·t^p2)·(+ζ^p1·t^p2) = -ζ^{2p1}·t^{2p2} → sign = -1
%   (a,b) = (2,1): DELA·DELB = (+ζ^p1·t^p2)·(-ζ^p1·t^p2) = -ζ^{2p1}·t^{2p2} → sign = -1
%   (a,b) = (2,2): DELA·DELB = (+ζ^p1·t^p2)·(+ζ^p1·t^p2) = +ζ^{2p1}·t^{2p2} → sign = +1
% For swapped triangle, signs are the SAME (both DELA and DELB flip sign, canceling)
% =========================================================================
sign_matrix = [+1, -1; -1, +1];

% Assemble 2x2 block
Block = zeros(2,2);
for a = 1:2
    for b = 1:2
        sgn = sign_matrix(a, b);
        
        % Triangle 1
        term1 = sgn .* Phi .* Wtotal;
        
        % Triangle 2 (swapped)
        term2 = sgn .* Phi_sw .* Wtotal_sw;
        
        Block(a,b) = sum(term1(:) + term2(:));
    end
end

end


function Block = local_adjacent(xe0, he, xf0, hf, s_func, sbar, kappa, ZETA, ETA, Wz, tol_r)
% LOCAL_ADJACENT: 4x4 local cell for adjacent elements using shared-node mapping:
%   T_i(xhat)  = x_shared - he * xhat
%   T_{i+1}(yhat) = x_shared + hf * yhat
% where x_shared = xe0 + he = xf0 (shared node).
%
% Inputs:
%   xe0, he      - left element origin and length
%   xf0, hf      - right element origin and length (xf0 should equal xe0+he)
%   ZETA, ETA    - flattened Duffy quad vectors (on [0,1]^2)
%   Wz           - flattened Duffy quadrature weights (same length)
%   s_func       - s(x) handle (vectorized)
%   sbar, kappa, tol_r - parameters
%
% Output:
%   Block (4x4) corresponds to local DOFs [e, e+1, f, f+1]

% Duffy mapping exponent
p1 = 1/(3 - 2*sbar);

% reference coords for transform
xhat = ZETA.^p1;           % vector
yhat = ZETA.^p1 .* ETA;    % vector
% shared node (common endpoint)
x_shared = xe0 + he;       % should equal xf0

% physical coordinates according to your notes
% physical coordinates according to your notes
x_phys = x_shared - he .* xhat;   % points on element i, measured from shared node leftwards
y_phys = x_shared + hf .* yhat;   % points on element i+1

% Robust r calculation
% r = |x-y| = |(x_shared - he*xhat) - (x_shared + hf*yhat)| = he*xhat + hf*yhat
r = he .* xhat + hf .* yhat;
r(r < tol_r) = tol_r;

% evaluate Phi and beta
[Phi, beta] = eval_Phi_and_beta(x_phys, y_phys, r, s_func, kappa);

% prefactor (exact from notes)
% prefactor (exact from notes) - REMOVED FACTOR 2 to sum both triangles explicitly
exp_z = (2*sbar - 2*beta - 2) / (3 - 2*sbar);
pref_base = (1 ./ (3 - 2*sbar)) .* (ZETA.^exp_z) .* ((1 + ETA).^(-(1 + 2*beta)));

% h-prefactor (geometric mean for non-uniform mesh)
h_prefactor = (he .* hf).^((1 - 2*beta)/2); %h^(1-2*beta)
pref = pref_base .* h_prefactor;

Wtotal = Wz .* pref;   % flattened vector of weights

% Helper to compute basis functions
    function [px, py] = get_basis_at(x_p, y_p)
        % 1) basis values for x_p on element e (left element)
        xi_e_at_x = (x_p - xe0) ./ he;
        inside_e_x = (xi_e_at_x >= -1e-14) & (xi_e_at_x <= 1+1e-14);
        psi_e_x1 = zeros(size(xi_e_at_x)); psi_e_x2 = zeros(size(xi_e_at_x));
        psi_e_x1(inside_e_x) = 1 - xi_e_at_x(inside_e_x);
        psi_e_x2(inside_e_x) =     xi_e_at_x(inside_e_x);

        % 2) basis values for y_p on element f (right element)
        xi_f_at_y = (y_p - xf0) ./ hf;
        inside_f_y = (xi_f_at_y >= -1e-14) & (xi_f_at_y <= 1+1e-14);
        psi_f_y1 = zeros(size(xi_f_at_y)); psi_f_y2 = zeros(size(xi_f_at_y));
        psi_f_y1(inside_f_y) = 1 - xi_f_at_y(inside_f_y);
        psi_f_y2(inside_f_y) =     xi_f_at_y(inside_f_y);
        
        % 3) basis of e evaluated at y_p
        xi_e_at_y = (y_p - xe0) ./ he;
        inside_e_y = (xi_e_at_y >= -1e-14) & (xi_e_at_y <= 1+1e-14);
        psi_e_y1 = zeros(size(xi_e_at_y)); psi_e_y2 = zeros(size(xi_e_at_y));
        psi_e_y1(inside_e_y) = 1 - xi_e_at_y(inside_e_y);
        psi_e_y2(inside_e_y) =     xi_e_at_y(inside_e_y);

        % 4) basis of f evaluated at x_p
        xi_f_at_x = (x_p - xf0) ./ hf;
        inside_f_x = (xi_f_at_x >= -1e-14) & (xi_f_at_x <= 1+1e-14);
        psi_f_x1 = zeros(size(xi_f_at_x)); psi_f_x2 = zeros(size(xi_f_at_x));
        psi_f_x1(inside_f_x) = 1 - xi_f_at_x(inside_f_x);
        psi_f_x2(inside_f_x) =     xi_f_at_x(inside_f_x);

        % Pack per local slot order [e, e+1, f, f+1]
        px = [psi_e_x1, psi_e_x2, psi_f_x1, psi_f_x2];
        py = [psi_e_y1, psi_e_y2, psi_f_y1, psi_f_y2];
    end

% 1. Original triangle (y < x)
[phi_x, phi_y] = get_basis_at(x_phys, y_phys);

% 2. Swapped triangle (x < y) - effectively swapping xhat/yhat roles
% Corresponds to x_phys_sw = x_shared - he * yhat
%                y_phys_sw = x_shared + hf * xhat
x_phys_sw = x_shared - he .* yhat;
y_phys_sw = x_shared + hf .* xhat;
[phi_x_sw, phi_y_sw] = get_basis_at(x_phys_sw, y_phys_sw);

% Compute Phi and prefactor for swapped triangle (important for variable s)
% Compute Phi and prefactor for swapped triangle (important for variable s)
% r_sw is same as r for adjacent case just with swapped points, wait
% x_phys_sw = x_shared - he * yhat
% y_phys_sw = x_shared + hf * xhat
% r_sw = |(x_shared - he*yhat) - (x_shared + hf*xhat)| = he*yhat + hf*xhat
r_sw = he .* yhat + hf .* xhat;
r_sw(r_sw < tol_r) = tol_r;
[Phi_sw, beta_sw] = eval_Phi_and_beta(x_phys_sw, y_phys_sw, r_sw, s_func, kappa);

exp_z_sw = (2*sbar - 2*beta_sw - 2) / (3 - 2*sbar);
pref_base_sw = (1 ./ (3 - 2*sbar)) .* (ZETA.^exp_z_sw) .* ((1 + ETA).^(-(1 + 2*beta_sw)));
h_prefactor_sw = (he .* hf).^((1 - 2*beta_sw)/2);
pref_sw = pref_base_sw .* h_prefactor_sw;
Wtotal_sw = Wz .* pref_sw;

% Assemble 4x4 block
Block = zeros(4,4);
for ii = 1:4
    DELA = phi_x(:,ii) - phi_y(:,ii);
    DELA_sw = phi_x_sw(:,ii) - phi_y_sw(:,ii);
    for jj = 1:4
        DELB = phi_x(:,jj) - phi_y(:,jj);
        DELB_sw = phi_x_sw(:,jj) - phi_y_sw(:,jj);
        
        % Sum contributions from both triangles
        term1 = (DELA .* DELB) .* Phi .* Wtotal;
        term2 = (DELA_sw .* DELB_sw) .* Phi_sw .* Wtotal_sw;
        
        Block(ii,jj) = sum(term1(:) + term2(:));
    end
end
end




function Block = local_far(xe0, he, xf0, hf, s_func, kappa, Xg, Yg, Wg, tol_r)
% LOCAL_FAR_BLOCK  Build 4x4 cell matrix for far element pair (e,f).
%
% Returns:
%   cell_matrix : 4x4 local cell matrix corresponding to local slots [e,e+1,f,f+1]
%   dofs        : [e, e+1, f, f+1]
%
% Assumes Xg,Yg,Wg are the vectorized tensor-product quadrature on [0,1]^2
% (i.e., produced by [Xg,Yg] = meshgrid(x01,x01); Wg = (wg01(:)*wg01(:)')'; Xg=Xg(:); Yg=Yg(:); Wg=Wg(:);)
%
% The code reconstructs the 1D nodes/weights (q0_i, w0_i) and (q0_j, w0_j),
% builds the 2D integration grid, evaluates gamma(x,y) and computes the 4x4 block
% exactly like your friend's snippet.

% reconstruct 1D quadrature length (assume square grid)
nq2 = numel(Xg);
nq = round(sqrt(nq2));
if nq^2 ~= nq2
    error('Xg,Yg length must be a perfect square (nq^2).');
end

% reshape into matrices to extract 1D nodes/weights
Xmat = reshape(Xg, nq, nq);
Ymat = reshape(Yg, nq, nq);
Wmat = reshape(Wg, nq, nq);

% 1D nodes (xhat on [0,1]) and 1D weights (wg01)
% 1D nodes (xhat on [0,1]) and 1D weights (wg01)
% In meshgrid(x,x):
% X varies across columns (index j). Xmat(i,j) = x(j).
% Y varies across rows (index i). Ymat(i,j) = x(i).
% We map index i to 'Left Element' (variable x) and index j to 'Right Element' (variable y).
% So q0_i should correspond to index i (varied by Ymat).
%    q0_j should correspond to index j (varied by Xmat).

q0_i = Ymat(:,1);          % varies with i (rows). Column vector.
q0_j = Xmat(1,:)';         % varies with j (cols). Row vector -> Column vector.
% recover 1D weights by summing the weight-matrix rows/cols
w0_i = sum(Wmat,2);        % sum across j gives weight for each xhat entry
w0_j = sum(Wmat,1)';       % sum across i gives weight for each yhat entry

% local reference values (4 local slots: [i, i+1, j, j+1])
nqi = numel(q0_i); nqj = numel(q0_j);
zero_i = zeros(nqi,1); zero_j = zeros(nqj,1);
ref0_values_i = [1 - q0_i, q0_i, zero_i, zero_i];   % (nqi x 4)
ref0_values_j = [zero_j, zero_j, 1 - q0_j, q0_j];   % (nqj x 4)

% physical quadrature coordinates for each element
X_i = xe0 + he * q0_i;    % (nqi x 1)
X_j = xf0 + hf * q0_j;    % (nqj x 1)

% build 2D grids for kernel evaluation
% ndgrid yields matrices where rows vary with X_i and columns with X_j
[XI, XJ] = ndgrid(X_i, X_j);   % size (nqi x nqj)

% evaluate kernel gamma on the grid: gamma(x,y) = C(x,y)*K_nu(kappa*r)/r^nu
R = abs(XI - XJ);
R(R < tol_r) = tol_r;
G = eval_gamma(XI, XJ, R, s_func, kappa);   % returns (nqi x nqj) matrix

% quadrature weight matrix: outer product of 1D weights times element Jacobians
Wi = (w0_i * he);   % (nqi x 1)
Wj = (w0_j * hf);   % (nqj x 1)
Wmat_phys = Wi * (Wj)';   % (nqi x nqj)

% assemble 4x4 cell matrix
Block = zeros(4,4);
for ii = 1:4
    phi_ii_x = ref0_values_i(:, ii);   % (nqi x 1)
    phi_ii_y = ref0_values_j(:, ii);   % (nqj x 1)
    % build diff_ii as (nqi x nqj) matrix = phi_ii_x - phi_ii_y'
    diff_ii = phi_ii_x - (phi_ii_y)';
    for jj = 1:4
        phi_jj_x = ref0_values_i(:, jj);
        phi_jj_y = ref0_values_j(:, jj);
        diff_jj = phi_jj_x - (phi_jj_y)';
        % integrand = G .* diff_ii .* diff_jj .* Wmat_phys
        integrand = G .* (diff_ii .* diff_jj) .* Wmat_phys;
        Block(ii, jj) = sum(integrand(:));
    end
end
end


function B = local_far_one_sided(xe0, he, xf0, hf, ...
                                 s_func, kappa, ...
                                 Xg, Yg, Wg, tol_r, ...
                                 interior_is_e)
% FAR interaction where exactly ONE element is interior
% Returns a 2x2 block on the interior element only

% physical quadrature points
x_phys = xe0 + he * Xg;
y_phys = xf0 + hf * Yg;

r = abs(x_phys - y_phys);
r(r < tol_r) = tol_r;

gamma_xy = eval_gamma(x_phys, y_phys, r, s_func, kappa);

% basis on reference
psi_x1 = 1 - Xg; psi_x2 = Xg;
psi_y1 = 1 - Yg; psi_y2 = Yg;

if interior_is_e
    % u(y)=0, v(y)=0
    phi1 = psi_x1;
    phi2 = psi_x2;
    jac = he * hf;
else
    % interior is f
    phi1 = psi_y1;
    phi2 = psi_y2;
    jac = he * hf;
end

B = zeros(2,2);
for a = 1:2
    pa = (a==1)*phi1 + (a==2)*phi2;
    for b = 1:2
        pb = (b==1)*phi1 + (b==2)*phi2;
        integrand = pa .* pb .* gamma_xy;
        B(a,b) = sum(integrand(:) .* Wg(:)) * jac;
    end
end
end



function gamma_xy = eval_gamma(xvec, yvec, rvec, s_func_handle, kappa)
% Evaluate gamma(x,y) = C(x,y) * K_nu(kappa*r) / r^nu, vectorized.
% Uses asymptotic for small z = kappa*r to avoid NaNs.
% Inputs xvec,yvec,rvec are same-size vectors (or arrays) flattened columnwise.

sx = s_func_handle(xvec);
sy = s_func_handle(yvec);
beta = 0.5 * (sx + sy);
nu = 0.5 + beta;

% C(x,y) = (1/(2 sqrt(pi))) * 2.^nu / |Gamma(-beta)| * kappa.^nu
%        = (1/sqrt(pi)) * 2.^(nu-1) * beta./gamma(1-beta) * kappa.^nu;

%Cxy = (1 ./ (2*sqrt(pi))) .* (2.^nu) ./ abs(gamma(-beta)) .* (kappa.^nu);
%when taking $\kappa \to 0$ we need to recover the C_{x,y} in the
%nonlocal fractional Laplacian which is 2^(nu)/sqrt(pi) * beta/gamma(1-beta) * kappa^nu
Cxy =  2.^(nu-1) .* beta .* kappa.^nu ./ (sqrt(pi) * gamma(1-beta));


z = kappa .* rvec;

% evaluate Bessel K_nu(z) robustly
K = besselk(nu, z);

% for very small z use asymptotic K_nu(z) ~ 0.5*Gamma(nu)*(0.5*z)^(-nu)
small_mask = (z < 1e-14);
if any(small_mask(:))
    zs = z(small_mask);
    if ~isscalar(nu)
        nus = nu(small_mask);
    else
        nus = nu;
    end
    Kas = 0.5 .* gamma(nus) .* (0.5 .* zs).^(-nus);
    K(small_mask) = Kas;
end

% gamma = C * K ./ r.^nu
% rvec already regularized by caller
rpow = rvec.^nu;
gamma_xy = Cxy .* K ./ rpow;

% keep real
gamma_xy = real(gamma_xy);
end


%%%%%%% --- helper routines --- %%%%%%%

function [Phi, beta] = eval_Phi_and_beta(xvec, yvec, rvec, s_func_handle, kappa)
% eval_Phi_and_beta  Numerically-stable evaluation of
%   Phi(x,y) = C(x,y) * K_nu(kappa*r) * r^nu
% and beta = (s(x)+s(y))/2.
%
% Inputs:
%   xvec, yvec, rvec   - arrays of same size (column/row/matrix) or scalars
%   s_func_handle      - function handle s = s_func_handle(x) (vectorized or scalar)
%   kappa              - positive scalar
%
% Output:
%   Phi  - same size as inputs, real-valued
%   beta - same size as inputs

% Tolerances / small constants
tol_z = 1e-14;         % threshold for small z = kappa*r where asymptotic used

% --- evaluate s(x) and s(y) and ensure vectorization ---
sx = s_func_handle(xvec);
sy = s_func_handle(yvec);

% Expand scalar outputs to match shapes of xvec/yvec
if isscalar(sx)
    sx = sx * ones(size(xvec));
end
if isscalar(sy)
    sy = sy * ones(size(yvec));
end

% check shapes
if ~isequal(size(sx), size(xvec)) || ~isequal(size(sy), size(yvec)) || ...
   ~isequal(size(xvec), size(yvec)) || ~isequal(size(xvec), size(rvec))
    error('eval_Phi_and_beta: input sizes mismatch. xvec,yvec,rvec,sx,sy must be same size.');
end

% compute beta and nu
beta = 0.5 .* (sx + sy);
nu = 0.5 + beta;

% --- compute C(x,y) robustly in log-space ---
% C(x,y) = (1/(2*sqrt(pi))) * 2^nu / |Gamma(-beta)| * kappa^nu
% logC = nu*log(2) - log(2*sqrt(pi)) + nu*log(kappa) - log(abs(Gamma(-beta)))
% Use gamma(-beta) directly for sign/abs (beta in (0,1) typically so gamma finite)
Gamma_mbeta = gamma(-beta);         % may be negative; fine for abs()
absGamma = abs(Gamma_mbeta);
% Avoid log(0)
absGamma(absGamma == 0) = realmin;
logC = nu .* log(2) - log(2*sqrt(pi)) + nu .* log(kappa) - log(absGamma);
Cxy =  exp(logC);    % positive by construction

% --- evaluate z and Bessel K ---
z = kappa .* rvec;   % same size

% Compute K_nu(z) using besselk where safe
% MATLAB supports array nu and z for besselk
K = besselk(nu, z);

% For very small z use asymptotic expansion safely in log-space:
% K_nu(z) ~ 0.5 * Gamma(nu) * (0.5*z)^(-nu)
small_mask = (z < tol_z);
if any(small_mask(:))
    zs = z(small_mask);
    nus = nu(small_mask);
    % compute logKas = log(0.5) + gammaln(nu) - nu * log(0.5*z)
    % protect against log(0) by adding tiny eps
    logKas = log(0.5) + gammaln(nus) - nus .* log(0.5 .* zs);
    Kas = exp(logKas);
    K(small_mask) = Kas;
end

% --- compute r^nu safely in log-space ---
log_rpow = nu .* log(rvec);
rpow = exp(log_rpow);

% --- final Phi ---
Phi = Cxy .* K .* rpow;

% ensure real output (small numerical imag may appear)
Phi = real(Phi);

end




function [x,w] = gaussLegendre(N)
% Gauss–Legendre nodes and weights on [0,1]

    % --- standard Golub–Welsch on [-1,1]
    beta = 0.5 ./ sqrt(1 - (2*(1:N-1)).^(-2));
    T = diag(beta,1) + diag(beta,-1);
    [V,D] = eig(T);

    x = diag(D);
    [x,ind] = sort(x);
    V = V(:,ind);
    w = 2 * (V(1,:).^2)';

    % --- map from [-1,1] to [0,1]
    x = 0.5 * (x + 1);
    w = 0.5 * w;

    x = x(:);
    w = w(:);
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [x,w]=lgwt(N,a,b)
% This script is for computing definite integrals using Legendre-Gauss 
% Quadrature. Computes the Legendre-Gauss nodes and weights on an interval
% [a,b] with truncation order N

N=N-1;
N1=N+1; N2=N+2;

xu=linspace(-1,1,N1)';

% Initial guess
y=cos((2*(0:N)'+1)*pi/(2*N+2))+(0.27/N1)*sin(pi*xu*N/N2);

% Legendre-Gauss Vandermonde Matrix
L=zeros(N1,N2);

% Derivative of LGVM
Lp=zeros(N1,N2);

% Compute the zeros of the N+1 Legendre Polynomial
% using the recursion relation and the Newton-Raphson method

y0=2;

% Iterate until new points are uniformly within epsilon of old points
while max(abs(y-y0))>eps
    
    L(:,1)=1;
    Lp(:,1)=0;
    
    L(:,2)=y;
    Lp(:,2)=1;
    
    for k=2:N1
        L(:,k+1)=( (2*k-1)*y.*L(:,k)-(k-1)*L(:,k-1) )/k;
    end
    
    Lp=(N2)*( L(:,N1)-y.*L(:,N2) )./(1-y.^2);   
    
    y0=y;
    y=y0-L(:,N2)./Lp;
    
end

% Linear map from[-1,1] to [a,b]
x=(a*(1-y)+b*(1+y))/2;      

% Compute the weights
w=(b-a)./((1-y.^2).*Lp.^2)*(N2/N1)^2;
end

function phi = phi_linear(x, x0, x1, left_p, right_p)
    if x <= left_p || x >= right_p || x <= x0 || x >= x1
        phi = [0; 0];
    else
        phi = [(x1 - x)/(x1 - x0); 
               (x - x0)/(x1 - x0)];
    end
end


function P = interp_matrix(x_fine, x_coarse)
% interp_matrix -- robust fine-by-coarse linear interpolation matrix
% Builds P (n_fine x n_coarse) such that u_fine ≈ P * u_coarse.
% This version parallelizes work across chunks of fine nodes (parfor-safe).
%
% Inputs:
%   x_fine   - column vector, sorted fine-grid node coordinates (n_f x 1)
%   x_coarse - column vector, sorted coarse-grid node coordinates (n_c x 1)
% Output:
%   P        - sparse matrix (n_f x n_c)

    x_fine = x_fine(:);
    x_coarse = x_coarse(:);

    n_f = numel(x_fine);
    n_c = numel(x_coarse);
    if n_f == 0 || n_c == 0
        P = sparse(n_f, n_c);
        return;
    end

    % Choose chunk size for parfor. If n_f small, single chunk avoids overhead.
    defaultChunk = 2000;
    chunkSize = min(defaultChunk, max(1, ceil(n_f / max(1, feature('numcores')))));
    nChunks = ceil(n_f / chunkSize);

    % Prepare cell arrays to collect partial rows/cols/vals from each chunk
    rowsC = cell(nChunks,1);
    colsC = cell(nChunks,1);
    valsC = cell(nChunks,1);

    % Chunked assembly (parfor)
    parfor ch = 1:nChunks
        idx_start = (ch-1)*chunkSize + 1;
        idx_end = min(ch*chunkSize, n_f);
        rows_local = zeros(0,1);
        cols_local = zeros(0,1);
        vals_local = zeros(0,1);

        % Use a local coarse-interval pointer for monotone search
        ci = 1;

        for fi = idx_start:idx_end
            xf = x_fine(fi);

            % Advance coarse interval pointer (monotone assumption)
            while ci < n_c && xf > x_coarse(ci+1)
                ci = ci + 1;
            end

            if xf <= x_coarse(1)
                % left of first coarse node -> assign to first coarse node
                rows_local(end+1,1) = fi;
                cols_local(end+1,1) = 1;
                vals_local(end+1,1) = 1;
            elseif xf >= x_coarse(end)
                % right of last coarse node -> assign to last coarse node
                rows_local(end+1,1) = fi;
                cols_local(end+1,1) = n_c;
                vals_local(end+1,1) = 1;
            else
                % interior: belongs to coarse interval [ci, ci+1]
                x0 = x_coarse(ci);
                x1 = x_coarse(ci+1);
                if x1 == x0
                    % degenerate interval (should not happen in normal meshes)
                    rows_local(end+1,1) = fi;
                    cols_local(end+1,1) = ci;
                    vals_local(end+1,1) = 1;
                else
                    t = (xf - x0) / (x1 - x0);
                    % two contributions: weight( ci ) = 1-t , weight( ci+1 ) = t
                    rows_local(end+1,1) = fi; 
                    cols_local(end+1,1) = ci;     
                    vals_local(end+1,1) = 1 - t;
                    rows_local(end+1,1) = fi; 
                    cols_local(end+1,1) = ci+1;   
                    vals_local(end+1,1) = t;
                end
            end
        end

        rowsC{ch} = rows_local;
        colsC{ch} = cols_local;
        valsC{ch} = vals_local;
    end % parfor

    % Concatenate partial results
    rows = vertcat(rowsC{:});
    cols = vertcat(colsC{:});
    vals = vertcat(valsC{:});

    % Build sparse matrix; duplicates are summed automatically by sparse()
    P = sparse(rows, cols, vals, n_f, n_c);
end

function S_outer = complement_assembling(kernel, x_nodes, R, s, kappa, quad_order)
Ne = length(x_nodes) - 1;
[ref_q, ref_w] = lgwt(quad_order, 0, 1);
ref_shape_values = [1 - ref_q, ref_q];

S_outer = zeros(Ne+1, Ne+1);

% Create a temporary cell array to store contributions for each element
S_temp = cell(Ne, 1);

parfor i = 1:Ne
    x_a = x_nodes(i);
    x_b = x_nodes(i+1);
    h = x_b - x_a;

    q_points = x_a + h * ref_q;
    weighted_kernel = h * ref_w .* kernel(q_points, R, s, kappa);
    cell_values = ref_shape_values' * (weighted_kernel .* ref_shape_values);

    % Store the local 2x2 contribution in a cell
    S_temp{i} = cell_values;
    
end

% Assemble contributions into the global matrix
for i = 1:Ne
    S_outer(i:i+1, i:i+1) = S_outer(i:i+1, i:i+1) + S_temp{i};
end

end



% complement_kernel (only) for the constant order case
function values = complement_bessel_kernel(X, R, s, kappa)  
  nu = 0.5 + s;
  % Re-applying Corrected normalization: 2^(nu) = 2^(s+0.5)
  % This is required for consistency with the interior kernel.
  coe = s * 2.^(s - 0.5) .* kappa.^nu ./ (sqrt(pi) .* gamma(1 - s));
  % coe = 2^(0.5 - max_s) * kappa^(0.5 + max_s) / (sqrt(pi) * abs(gamma(-max_s)));
  values = coe * (compute_integral((R - X), s, kappa) + compute_integral((R + X), s, kappa));
end


function values = compute_integral(x, s, kappa, varargin)
    % Computes the integral int_x^infty K_{1/2+s}(kappa*t) / t^{1/2+s} dt
    % Inputs:
    %   x     - Lower limit (positive, may be very close to zero)
    %   s     - Parameter in (0,1)
    %   kappa - Positive parameter
    %   Optional: 'RelTol' and 'AbsTol' for quadrature tolerance
    % Output:
    %   result - Numerical value of the integral

    % Parse optional tolerance parameters
    p = inputParser;
    addParameter(p, 'RelTol', 1e-12);
    addParameter(p, 'AbsTol', 1e-16);
    parse(p, varargin{:});
    rel_tol = p.Results.RelTol;
    abs_tol = p.Results.AbsTol;

    values = zeros(size(x));

        % Define the integrand function
    function y = integrand(t)
        % Avoid t=0 explicitly (though x>0 guarantees t>=x>0)
        y = zeros(size(t));
        for i = 1:length(t)
            if t(i) > 0
                % Compute K_{1/2+s}(kappa*t) using besselk
                bessel_val = besselk_modified(1/2+s, kappa * t(i));
                % Handle potential overflow/underflow by working in log space if needed
                if bessel_val > 0
                    y(i) = bessel_val / (t(i)^(1/2 + s));
                else
                    % Fallback: compute log of integrand and exponentiate
                    log_bessel = log(besselk_modified(1/2+s, kappa * t(i)));
                    log_denom = (1/2 + s) * log(t(i));
                    y(i) = exp(log_bessel - log_denom);
                end
            else
                y(i) = 0; % Should not occur since x>0
            end
        end
    end

    for idx = 1:length(x)
        values(idx) = quadgk(@integrand, x(idx), Inf, 'RelTol', rel_tol, 'AbsTol', abs_tol);
    end

 
end

% modified besslel function to handle small and large arguments
function values = besselk_modified(nu, z)
    tol_small = 1e-14; % threshold for small-argument asymptotic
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

function vals = safe_rhs(x, s, kappa)
  coef =  2^(s + 0.5) * kappa^(s + 0.5) / (sqrt(pi) * gamma(1-s));
  eps_x = 1e-12;
  xarr = x;
  % ensure vectorization and preserve shape
  siz = size(xarr);
  xvec = xarr(:);
  xabs = max(abs(xvec), eps_x);
  nu_local = abs(0.5 - s);
  z = kappa .* xabs;
  vals_vec = coef .* besselk(nu_local, z) .* (xabs.^(0.5 - s));
  vals = reshape(vals_vec, siz);
end


function [mesh_points, cell_sizes] = generate_smooth_mesh(x_initial, x_last, num_cells, varargin)
% GENERATE_SMOOTH_MESH Creates a mesh with smoothly varying cell sizes
%
% Inputs:
%   x_initial  - Initial point of the mesh
%   x_last     - Last point of the mesh
%   num_cells  - Number of cells in the mesh
%   varargin   - Optional parameters:
%                'ratio' - ratio between consecutive cell sizes
%                'min_cell_ratio' - minimum cell size as fraction of average (default: 0.05)
%
% Outputs:
%   mesh_points - Array of DISTINCT mesh points (size: num_cells + 1)
%   cell_sizes  - Array of cell sizes (size: num_cells)

    % Parse optional inputs
    p = inputParser;
    addParameter(p, 'ratio', [], @(x) isnumeric(x) && x > 0);
    addParameter(p, 'min_cell_ratio', 0.05, @(x) isnumeric(x) && x > 0 && x <= 1);
    parse(p, varargin{:});
    
    ratio = p.Results.ratio;
    min_cell_ratio = p.Results.min_cell_ratio;
    
    % Total length
    L = x_last - x_initial;
    h_avg = L / num_cells;
    h_min_allowed = min_cell_ratio * h_avg;
    
    % If ratio not provided, calculate it for smooth variation
    if isempty(ratio)
        if num_cells <= 10
            ratio = 1.0; % Uniform mesh for small number of cells
        else
            % Calculate safe ratio
            % For n cells with ratio r, smallest/largest = r^(-(n-1))
            % We want smallest >= min_cell_ratio * h_avg
            % Conservative approach: limit max variation
            max_variation = min(10.0, 1/min_cell_ratio);  % Max 10x variation
            ratio = max_variation^(1/(num_cells-1));
            ratio = min(ratio, 1.2);  % Cap at 1.2 for stability
        end
    end
    
    % Calculate mesh using geometric progression with safety checks
    if abs(ratio - 1.0) < 1e-10
        % Uniform mesh
        h0 = L / num_cells;
        cell_sizes = h0 * ones(1, num_cells);
    else
        % Try initial ratio
        [h0, ratio_adjusted] = compute_safe_geometric_mesh(L, num_cells, ratio, h_min_allowed);
        
        if ratio_adjusted ~= ratio
            fprintf('Note: Ratio adjusted from %.6f to %.6f to ensure distinct points\n', ...
                    ratio, ratio_adjusted);
            ratio = ratio_adjusted;
        end
        
        % Generate cell sizes
        cell_sizes = h0 * ratio.^(0:num_cells-1);
    end
    
    % Generate mesh points
    mesh_points = zeros(1, num_cells + 1);
    mesh_points(1) = x_initial;
    
    for i = 1:num_cells
        mesh_points(i+1) = mesh_points(i) + cell_sizes(i);
    end
    
    % Ensure last point is exactly x_last (correct for numerical errors)
    mesh_points(end) = x_last;
    
    % Recalculate last cell size for consistency
    cell_sizes(end) = mesh_points(end) - mesh_points(end-1);
    
    % Verify all points are distinct
    min_spacing = min(diff(mesh_points));
    relative_tol = eps(max(abs([x_initial, x_last]))) * 100;
    
    if min_spacing < relative_tol
        warning('Mesh has very small spacing (%.2e). Falling back to uniform mesh.', min_spacing);
        % Fallback to uniform mesh
        mesh_points = linspace(x_initial, x_last, num_cells + 1);
        cell_sizes = diff(mesh_points);
        ratio = 1.0;
    end
    

end

function [h0, ratio_final] = compute_safe_geometric_mesh(L, n, ratio, h_min_allowed)
    % Compute h0 for geometric series with safety checks
    % Returns adjusted ratio if needed
    
    % Initial calculation
    if abs(ratio - 1.0) < 1e-10
        h0 = L / n;
        ratio_final = 1.0;
        return;
    end
    
    % Geometric series: sum = h0 * (r^n - 1)/(r - 1) = L
    h0 = L * (ratio - 1) / (ratio^n - 1);
    
    % Check minimum cell size
    if ratio < 1
        h_min = h0 * ratio^(n - 1);  % Last cell is smallest
    else
        h_min = h0;  % First cell is smallest
    end
    
    % If minimum is acceptable, return
    if h_min >= h_min_allowed * 0.9  % 10% tolerance
        ratio_final = ratio;
        return;
    end
    
    % Need to adjust ratio - use bisection to find safe ratio
    if ratio < 1
        % Decreasing cells - find ratio in [ratio, 1)
        ratio_final = find_safe_ratio_bisection(L, n, h_min_allowed, ratio, 0.999, 'decreasing');
    else
        % Increasing cells - find ratio in (1, ratio]
        ratio_final = find_safe_ratio_bisection(L, n, h_min_allowed, 1.001, ratio, 'increasing');
    end
    
    % Recalculate h0 with adjusted ratio
    h0 = L * (ratio_final - 1) / (ratio_final^n - 1);
end

function ratio_safe = find_safe_ratio_bisection(L, n, h_min_target, r_low, r_high, mode)
    % Use bisection to find ratio that gives desired minimum cell size
    % while maintaining total length L
    
    max_iter = 50;
    tol = 1e-6;
    
    for iter = 1:max_iter
        r_mid = 0.5 * (r_low + r_high);
        
        % Calculate h0 for this ratio
        if abs(r_mid - 1.0) < 1e-10
            h0 = L / n;
        else
            h0 = L * (r_mid - 1) / (r_mid^n - 1);
        end
        
        % Calculate minimum cell size
        if strcmp(mode, 'decreasing')
            h_min = h0 * r_mid^(n - 1);
        else
            h_min = h0;
        end
        
        % Check convergence
        if abs(h_min - h_min_target) < tol * h_min_target
            ratio_safe = r_mid;
            return;
        end
        
        % Update bounds
        if h_min < h_min_target
            % Need larger minimum -> adjust ratio toward 1
            if strcmp(mode, 'decreasing')
                r_low = r_mid;  % Increase ratio (toward 1)
            else
                r_high = r_mid;  % Decrease ratio (toward 1)
            end
        else
            % Minimum is too large -> adjust ratio away from 1
            if strcmp(mode, 'decreasing')
                r_high = r_mid;
            else
                r_low = r_mid;
            end
        end
        
        % Safety check
        if abs(r_high - r_low) < 1e-10
            ratio_safe = r_mid;
            return;
        end
    end
    
    % Return midpoint if max iterations reached
    ratio_safe = 0.5 * (r_low + r_high);
end


function diagnose_asymmetry(x_nodes, left_p, right_p, s_func, sbar, kappa, ...
                            Q_ident_adj, Q_far, A_full, F_full)
% Recompute local blocks for all element pairs and compare contributions
% to the leftmost interior node and its mirror. Print ranked differences.
%
% Inputs:
%  x_nodes        - full node vector (including boundaries)
%  left_p, right_p - interior domain endpoints
%  s_func, sbar, kappa - kernel parameters
%  Q_ident_adj, Q_far  - quadrature orders used by assembly
%  A_full, F_full - (optional) assembled full matrices (for final check)
%
% NOTE: requires your local_identical, local_adjacent, local_far,
%       and local_far_one_sided, eval_gamma, eval_Phi_and_beta, gaussLegendre etc.
%       to be on the path.

if nargin < 8, error('Provide at least x_nodes, left_p, right_p, s_func, sbar, kappa, Q_ident_adj, Q_far'); end
if nargin < 11, A_full = []; F_full = []; end

tol_r = 1e-14;
nNodes = numel(x_nodes);
Ne = nNodes - 1;
h = diff(x_nodes);

% quadrature sets (same as your assembler)
[x01, w01] = gaussLegendre(Q_far);
[Xg, Yg] = meshgrid(x01, x01); Wg = (w01(:)*w01(:)')'; Xg = Xg(:); Yg = Yg(:); Wg = Wg(:);

[zeta, wz] = gaussLegendre(Q_ident_adj);
[ZETA, T] = meshgrid(zeta, zeta); ZETA=ZETA(:); T=T(:); Wz = (wz(:)*wz(:)')'; Wz = Wz(:);
ETA = T;

% identify interior indices (same selection as your code)
interior_mask = (x_nodes > left_p) & (x_nodes < right_p);
interior_nodes = find(interior_mask);
if isempty(interior_nodes)
    error('No interior nodes found. Check left_p/right_p.');
end

% leftmost and rightmost interior node global indices
g_left = interior_nodes(1);
g_right = interior_nodes(end);

fprintf('Inspecting contributions to global DOFs %d (x=%g) and %d (x=%g)\n', ...
        g_left, x_nodes(g_left), g_right, x_nodes(g_right));

% Mirror mapping function for elements and nodes (symmetric domain assumed)
mirror_node = @(idx) find(abs(x_nodes + x_nodes(idx)) < 1e-12, 1, 'first');
if isempty(mirror_node(g_left))
    warning('Mirror of left node not found exactly by sign: using nearest.');
    [~,mirror_idx] = min(abs(x_nodes + x_nodes(g_left)));
    mirror_node = @(idx) mirror_idx;
end
g_left_mirror = mirror_node(g_left);
g_right_mirror = mirror_node(g_right); % should equal g_left
fprintf('mirror of left idx = %d ; mirror of right idx = %d\n', g_left_mirror, g_right_mirror);

% Storage for per-pair contributions:
% We'll store contributions to single row entries for each global DOF:
contrib_left = zeros(Ne, Ne);   % entry (e,f) contribution to row g_left (sum over column contributions)
contrib_right = zeros(Ne, Ne);  % entry (e,f) for row g_right

% For clarity: iterate e=1..Ne, f=e..Ne (upper triangle same as assembler)
for e = 1:Ne
    xe0 = x_nodes(e); he = h(e); xe1 = x_nodes(e+1);
    elem_i_interior = (xe1 >= left_p) && (xe0 <= right_p);
    for f = e:Ne
        xf0 = x_nodes(f); hf = h(f); xf1 = x_nodes(f+1);
        elem_j_interior = (xf1 >= left_p) && (xf0 <= right_p);

        % skip both exterior pairs (your assembler also skipped)
        if (~elem_i_interior) && (~elem_j_interior)
            continue;
        end

        % Decide which block to compute and the DOF list it corresponds to
        if elem_i_interior && elem_j_interior
            if e == f
                B = local_identical(xe0, he, s_func, sbar, kappa, ZETA, T, Wz, tol_r); % 2x2
                dofs = [e, e+1];
            elseif abs(e-f) == 1
                B = local_adjacent(xe0, he, xf0, hf, s_func, sbar, kappa, ZETA, ETA, Wz, tol_r); %4x4
                dofs = [e, e+1, f, f+1];
            else
                B = local_far(xe0, he, xf0, hf, s_func, kappa, Xg, Yg, Wg, tol_r); %4x4
                dofs = [e, e+1, f, f+1];
            end
        else
            % one-sided far: interior-exterior interaction collapses to 2x2 on interior dofs
            if elem_i_interior && ~elem_j_interior
                B = local_far_one_sided(xe0, he, xf0, hf, s_func, kappa, Xg, Yg, Wg, tol_r, true);
                dofs = [e, e+1];
            else
                B = local_far_one_sided(xe0, he, xf0, hf, s_func, kappa, Xg, Yg, Wg, tol_r, false);
                dofs = [f, f+1];
            end
        end

        % Now B may be 2x2 or 4x4 and dofs length matches
        % We need the total contribution of this block to the row of node g_left and g_right.
        % For that, find all columns in dofs and sum B(row_index_of_g, :)
        % Note assembly used upper triangle triplets and mirrored; but each block contributes
        % to both A(i,j) and A(j,i) after symmetrization. Since solver used full A (symmetrized),
        % we compare contributions consistently by summing the row after symmetric assembly.

        % Build a temporary local-to-global small dense assembled block (merged duplicates)
        [Ii, Jj, Vv] = block_to_triplets(B, dofs);
        % Reconstruct the merged local matrix Mloc (unique dofs)
        if isempty(Ii)
            continue;
        end
        global_dofs = unique([Ii; Jj]);
        Mloc = zeros(numel(global_dofs));
        for k = 1:numel(Ii)
            iidx = find(global_dofs == Ii(k),1);
            jidx = find(global_dofs == Jj(k),1);
            Mloc(iidx,jidx) = Mloc(iidx,jidx) + Vv(k);
            if iidx ~= jidx
                Mloc(jidx,iidx) = Mloc(jidx,iidx) + Vv(k); % mirror because assembler symmetrized
            end
        end

        % contribution to row g_left: if g_left in global_dofs, take that row, else zero
        posL = find(global_dofs == g_left);
        if ~isempty(posL)
            % sum of absolute and signed contributions to the row (we care about signed)
            contrib_left(e,f) = sum(Mloc(posL, :));  % row-sum of local block (A(i, :))
        else
            contrib_left(e,f) = 0;
        end

        posR = find(global_dofs == g_right);
        if ~isempty(posR)
            contrib_right(e,f) = sum(Mloc(posR, :));
        else
            contrib_right(e,f) = 0;
        end
    end
end

% Now produce diagnostics
% Total contributions aggregated per pair (upper triangle). Mirror to full indices for presentation.
pairs = [];
vals_left = [];
vals_right = [];
for e = 1:Ne
    for f = e:Ne
        vL = contrib_left(e,f);
        vR = contrib_right(e,f);
        if (vL ~= 0) || (vR ~= 0)
            pairs = [pairs; e, f]; %#ok<AGROW>
            vals_left = [vals_left; vL]; %#ok<AGROW>
            vals_right = [vals_right; vR]; %#ok<AGROW>
        end
    end
end

% differences and ranking
deltas = vals_left - vals_right;
[delta_sorted, idxs] = sort(abs(deltas), 'descend');

fprintf('\nTop contributions difference (left - right) by element pair (e,f):\n');
fprintf(' rank  e   f    left       right      diff_abs     diff_signed\n');
topn = min(20, numel(idxs));
for k = 1:topn
    ii = idxs(k);
    e = pairs(ii,1); f = pairs(ii,2);
    fprintf('%4d %3d %3d  %10.4e  %10.4e  %10.4e  %10.4e\n', ...
        k, e, f, vals_left(ii), vals_right(ii), abs(deltas(ii)), deltas(ii));
end

% also print global row difference (A_row_left - A_row_right)
% Reconstruct aggregate rows by summing contributions of all pairs per column index:
% We'll build full A_check by summing all Mloc contributions to global sparse matrix (small N)
A_check = sparse(nNodes, nNodes);
for e = 1:Ne
    for f = e:Ne
        % recompute same Mloc as above quickly:
        xe0 = x_nodes(e); he = h(e); xf0 = x_nodes(f); hf = h(f);
        % Determine block as before (recompute)
        xf0 = x_nodes(f);
        % use same logic as earlier to compute B and dofs
        % (duplicate code omitted for brevity here; we'll just use earlier stored contributions to rebuild)
    end
end

% Print aggregated totals
total_left = sum(vals_left);
total_right = sum(vals_right);
fprintf('\nAggregated sum over all pairs: left_total = %.6e ; right_total = %.6e ; difference = %.6e\n', total_left, total_right, total_left - total_right);

% Also compute direct row difference from A_full if provided
if ~isempty(A_full)
    rowL_A = full(sum(A_full(g_left, :)));
    rowR_A = full(sum(A_full(g_right, :)));
    fprintf('Row sums from A_full: left = %.6e ; right = %.6e ; diff = %.6e\n', rowL_A, rowR_A, rowL_A - rowR_A);
end

end



function x = generate_graded_mesh(a, b, N, mu)
% Algebraically graded mesh for fractional Laplacian
% Grading exponent mu: larger = more refinement at endpoints

% Map from uniform [0,1] to graded [a,b]
% Use symmetric grading toward both endpoints
t = linspace(0, 1, N+1);
% Grading function: concentrates points at t=0 and t=1
% formula: 0.5 * (1 + sign(2*t - 1) .* abs(2*t - 1).^mu)
term = abs(2*t - 1).^mu;
x_ref = 0.5 * (1 + sign(2*t - 1) .* term);

x = a + (b - a) * x_ref;

% Fix endpoints exactly
x(1) = a;
x(end) = b;
end
