function [x_interior, A_int,  F_int, M_int] = assemble_for_power_streamed( ...
    power, left_p, right_p, ex_left_p, ex_right_p, ...
    N_out_scale, ...
    s, kappa, f, Q_ident_adj, Q_far, is_s_const)

% ASSEMBLE_FOR_POWER_STREAMED
% Streamed, memory-friendly assembler (no arrayfun anywhere).
% Inputs:
%  - s (scalars or function handles).
%  - is_s_const indicates whether s is constant (true/false).
% Outputs:
%  - x_interior, A_int, M_int (interior nodes and matrices)

    % -----------------------
    % Build mesh (interior + exterior)
    % -----------------------
    
    
    
    h_in = 2^(-power);
    interior_nodes = (left_p : h_in : right_p);
    N_out = N_out_scale(power);

    if N_out == 2^power * (ex_right_p - right_p)
        x_nodes = (ex_left_p: 1/N_out : ex_right_p); 
    else
        [left_outer_nodes, ~] = generate_smooth_mesh(ex_left_p, left_p-h_in, N_out, 'ratio', 1.02);
        [right_outer_nodes, ~] = generate_smooth_mesh(right_p+h_in,ex_right_p, N_out, 'ratio', 1.02);
        x_nodes = [left_outer_nodes, interior_nodes, right_outer_nodes];
        [x_nodes, ~] = unique(x_nodes, 'stable');
    end
    N = length(x_nodes) - 1;
    Nnodes = N + 1;
    nodes = [1:N; 2:N+1]';

    % -------------------------
    % Determine s_bar for templates (need some representative)
    % -------------------------
    if is_s_const
       s_bar = s;
    else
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
        [qb, wb] = lgwt(Q_ident_adj, x0, x1);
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


    fprintf('Power = %d-- done creating F and K\n', power);

    % -------------------------
    % Nonlocal S assembly (upper triangle) using case-based helpers
    % -------------------------
    trip_rows = cell(N,1); trip_cols = cell(N,1); trip_vals = cell(N,1);

    parfor ii = 1:N
        % ii is element i
        xi0 = x_nodes(ii); xi1 = x_nodes(ii+1);
        glob_i = nodes(ii,:);
        elem_i_outside = (xi1 <= left_p) || (xi0 >= right_p);

        % preallocate buffers for triplets for element ii
        est_per_pair = 16;
        cap = est_per_pair * (N - ii + 1);
        rows_buf = zeros(cap,1,'int32');
        cols_buf = zeros(cap,1,'int32');
        vals_buf = zeros(cap,1);
        cnt = 0;

        for jj = ii:N
            xj0 = x_nodes(jj); xj1 = x_nodes(jj+1);
            glob_j = nodes(jj,:);
            elem_j_outside = (xj1 <= left_p) || (xj0 >= right_p);

            % skip if both elements have zero support in interior
            if elem_i_outside && elem_j_outside
                continue
            end

            % determine caseFlag from boundaries
            if (xi0 == xj0) && (xi1 == xj1)
                caseFlag = 'identical';
            elseif (abs(xi1 - xj0) < 1e-14) || (abs(xj1 - xi0) < 1e-14)
                caseFlag = 'adjacent';
            else
                caseFlag = 'far';
            end

            % compute local 4x4 block using boundaries + caseFlag
            if is_s_const
                % constant s: s is scalar in workspace
                Block = compute_local_block_const_bounds(xi0, xi1, xj0,...
                    xj1, kappa, s, s_bar, left_p, right_p, caseFlag, Q_ident_adj, Q_far);
                
%                 Block1 = compute_local_block_const_bounds(xj0,xj1, xi0, xi1, kappa, s,...
%                     s_bar, left_p, right_p, caseFlag, Q_ident_adj, Q_far);
%                 
%                 if strcmp(caseFlag, 'identical') || strcmp(caseFlag, 'adjacent')
%                     fprintf('Case Flag = %s, ||Bij - Bji.''||_F = %.3e, ii= %d, jj= %d\n',caseFlag, norm(Block - Block1.', 'fro'), ii, jj);
%                 end
%                 if ii == 622 && jj == 623
%                     disp(Block)
%                     disp(Block1)
%                 end
            else
                Block = compute_local_block_var_bounds(xi0, xi1, xj0,...
                    xj1, kappa, s, s_bar, left_p, right_p, caseFlag, Q_ident_adj, Q_far);
            end

            % write nonzeros into preallocated buffers
            nzmask = (Block ~= 0);
            if any(nzmask(:))
                [mi, mj] = find(nzmask);
                vals = Block(nzmask);
                m = numel(vals);
                if jj == ii
                    glob = glob_i; %1 x 2
                else
                    glob = [glob_i, glob_j];      % 1x4
                end
                rows_loc = glob(mi).';
                cols_loc = glob(mj).';

                rows_buf(cnt+1:cnt+m) = int32(rows_loc);
                cols_buf(cnt+1:cnt+m) = int32(cols_loc);
                vals_buf(cnt+1:cnt+m) = vals;
                cnt = cnt + m;
            end
        end % jj loop

        % trim and export
        if cnt > 0
            rows_local = double(rows_buf(1:cnt));
            cols_local = double(cols_buf(1:cnt));
            vals_local = vals_buf(1:cnt);
        else
            rows_local = zeros(0,1); cols_local = zeros(0,1); vals_local = zeros(0,1);
        end
        trip_rows{ii} = rows_local;
        trip_cols{ii} = cols_local;
        trip_vals{ii} = vals_local;
    end % parfor ii


    % -------------------------
    % Merge triplets in chunks (unchanged)
    % -------------------------
    chunk = 500;
    ncell = numel(trip_rows);
    S = zeros(Nnodes, Nnodes);
    ki = 1;
    while ki <= ncell
        kend = min(ncell, ki + chunk - 1);
        rows_chunk = vertcat(trip_rows{ki:kend});
        cols_chunk = vertcat(trip_cols{ki:kend});
        vals_chunk = vertcat(trip_vals{ki:kend});
        if ~isempty(rows_chunk)
            S_batch = full(sparse(rows_chunk, cols_chunk, vals_chunk, Nnodes, Nnodes));
            S = S + S_batch;
            clear S_batch
            clear rows_chunk cols_chunk vals_chunk
        end
        for ii = ki:kend
            trip_rows{ii} = []; trip_cols{ii} = []; trip_vals{ii} = [];
        end
        ki = kend + 1;
        fprintf('Merged chunk ending at cell %d / %d. nnz(S) = %d\n', kend, ncell, nnz(S));
    end

    S = (S + S.')/2;

    % -------------------------
    % Restrict to interior and return
    % -------------------------
    interior_idx = find(x_nodes > left_p & x_nodes < right_p);
    A = K + S;
    A_int = A(interior_idx, interior_idx);
    x_interior = x_nodes(interior_idx);
    F_int = F(interior_idx);
    M_int = M(interior_idx, interior_idx);
end

%% -----------------------------------------------------
function Block = compute_local_block_const_bounds(xi0, xi1, xj0, xj1, kappa, s, s_bar, left_p, right_p, caseFlag, Q_ident_adj, Q_far)
% Constant-s helper (identical / adjacent / far)
% Now uses tensor-product Gauss on [0,1]^2 for the transformed branches
% Q_trans : number of Gauss points for zeta and t on [0,1]

h_i = xi1 - xi0;
h_j = xj1 - xj0;

% smoothing exponents (global supremum s_bar)
alpha = 1 / (3 - 2*s_bar);
beta_e = 1 / (2 - 2*s_bar);
outerPref = 2 * alpha * beta_e;  % symmetry * alpha*beta_e combined

% constant beta/nu for this helper
beta_const = s;
nu = 0.5 + beta_const;

% smooth prefactor Cpref (d = 1)
Gm = gamma(-beta_const);
if ~isfinite(Gm)
    error('Gamma(-beta) singular for beta = %g', beta_const);
end
Cpref =  (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu) .* (kappa .^ nu) ./ abs(Gm);


% finite limit of Phi = C * K_nu(kappa r) * r^nu as r -> 0
Phi_limit_const = (1 ./ (2 .* sqrt(pi))) .* (2 .^ (2 .* nu - 1)) .* gamma(nu) ./ abs(Gm);
pref =  (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu) .* (kappa .^ nu) ./ abs(Gm);
% prepare mapping functions depending on caseFlag (identical/adjacent)
switch caseFlag
    case 'identical'
        mapTx = @(xi) xi0 + h_i .* xi;
        mapTy = @(xiEta) xj0 + h_j .* xiEta;
    case 'adjacent'
        if abs(xi1 - xj0) < 1e-14
            % shared vertex xi1 == xj0, put shared vertex at xi=0
            mapTx = @(xi) xi1 - h_i .* xi;   % xi1 - h_i * xi
            mapTy = @(xiEta) xj0 + h_j .* xiEta;
        elseif abs(xj1 - xi0) < 1e-14
            mapTx = @(xi) xi0 + h_i .* xi;
            mapTy = @(xiEta) xj1 - h_j .* xiEta; %xj1 - h_j*xiEta
        else
            mapTx = @(xi) xi0 + h_i .* xi;
            mapTy = @(xiEta) xj0 + h_j .* xiEta;
        end
    otherwise % 'far' handled elsewhere
        mapTx = @(xi) xi0 + h_i .* xi;
        mapTy = @(xiEta) xj0 + h_j .* xiEta;
end

tol = 1e-14;
% ---------- Far case: tensor Gauss on physical elements ----------
if strcmp(caseFlag, 'far')
    [qa, wa] = lgwt(Q_far, xi0, xi1);
    [qb, wb] = lgwt(Q_far, xj0, xj1);

    Block = zeros(4,4);
    for a = 1:length(qa)
        x = qa(a);
        tx = (x - xi0) / h_i;
        phi_x = [1 - tx; tx];
        for b = 1:length(qb)
            y = qb(b);
            ty = (y - xj0) / h_j;
            phi_y = [1 - ty; ty];

            % kernel
            r = abs(x - y);
            if r < tol
                gamma_val = Cpref .* (gamma(nu) .* 2.^(nu - 1) .* (kappa .^ (-nu))) .* (r .^ (-2 .* nu));
            else
                gamma_val = Cpref .* besselk(nu, kappa .* r) ./ (r .^ nu);
            end

            % cross-evaluations
            t_j_x = (x - xj0) / h_j;
            phi_j_x = [0;0];
            if (t_j_x >= 0) && (t_j_x <= 1) && (x >= left_p) && (x <= right_p)
                phi_j_x = [1 - t_j_x; t_j_x];
            end
            t_i_y = (y - xi0) / h_i;
            phi_i_y = [0;0];
            if (t_i_y >= 0) && (t_i_y <= 1) && (y >= left_p) && (y <= right_p)
                phi_i_y = [1 - t_i_y; t_i_y];
            end

            psi_x_vec = [phi_x(1); phi_x(2); phi_j_x(1); phi_j_x(2)];
            psi_y_vec = [phi_i_y(1); phi_i_y(2); phi_y(1); phi_y(2)];

            D = psi_x_vec - psi_y_vec;
            wprod = wa(a) * wb(b);
            Block = Block + (wprod * gamma_val) * (D * D');
        end
    end
    return;
end

% ---------- Transformed case (identical or adjacent): Gauss on [0,1]^2 ----------
% Use tensor-product Gauss nodes on [0,1] for zeta and t
[zetas, wz] = lgwt(Q_ident_adj, 0, 1);
[ts, wt]   = lgwt(Q_ident_adj, 0, 1);

% IDENTICAL: only element-local DOFs -> 2x2 block
if strcmp(caseFlag,'identical')
    % t-exponent for identical: pt = (2*s_bar - 2*beta)/(2 - 2*s_bar) * (after t substitution multiply by beta_e)
    pt = (2 .* s_bar - 2 .* beta_const) .* beta_e;
    pz = (2 .* s_bar - 2 .* beta_const) .* alpha;  % scalar
    % hcomb uses local beta (as in your formulas): h^(1 - 2 beta)
    hcomb = h_i .^ (1 - 2 .* beta_const);
    Block = zeros(2,2);
    for m = 1:2
        for n = m:2
            I = 0.0;
            for iz = 1:length(zetas)
                zeta = zetas(iz);
                xi = zeta .^ alpha;
                for it = 1:length(ts)
                    t = ts(it);
                    eta = 1 - t .^ beta_e;
                    xiEta = xi .* eta;

                    x = mapTx(xi);     % element i point
                    y = mapTy(xiEta);  % same element mapped
                    r = abs(x - y);
                    z = kappa .* r;

                    % Phi (vectorized, small-r handled pointwise)
                    if r < tol
                        Phi_val = Phi_limit_const;
                    else
                        Phi_val = pref .* besselk(nu, z) .* (r .^ nu);
                    end

                    % local element basis evaluated at xi (no cross-evals because identical)
                    phi_i_x1 = 1 - xi;
                    phi_i_x2 = xi;
                    % phi at y on same element (local coordinate)
                    t_i_y = (y - xi0) ./ h_i;
                    mask_i_y = (t_i_y >= 0) & (t_i_y <= 1) & (y >= left_p) & (y <= right_p);
                    phi_i_y1 = (1 - t_i_y) .* mask_i_y;
                    phi_i_y2 = (t_i_y) .* mask_i_y;

                    % pick psi indices in local 2x2 ordering:
                    switch m
                        case 1, psi_m_x = phi_i_x1; psi_m_y = phi_i_y1;
                        case 2, psi_m_x = phi_i_x2; psi_m_y = phi_i_y2;
                    end
                    switch n
                        case 1, psi_n_x = phi_i_x1; psi_n_y = phi_i_y1;
                        case 2, psi_n_x = phi_i_x2; psi_n_y = phi_i_y2;
                    end

                    diff_m = psi_m_x - psi_m_y;
                    diff_n = psi_n_x - psi_n_y;

                    integrand_val = hcomb .* (zeta .^ pz) .* (t .^ pt) .* (diff_m .* diff_n) .* Phi_val;
                    I = I + (wz(iz) * wt(it)) * integrand_val;
                end
            end
            Block(m,n) = outerPref * I;
            if n ~= m
                Block(n,m) = Block(m,n);
            end
        end
    end
    % Return 2x2 block (assembler must place into 4x4 pattern if needed)
    return
end

if strcmp(caseFlag, 'adjacent')
    % exponents pz and pt (constant here because beta = s)
    pz = (2 .* s_bar - 2 .* beta_const) * alpha;  % scalar
    pt = (1 + 2 .* s_bar) * beta_e;  % scalar
    hcomb = h_i .^ (1 - 2 .* beta_const); 
    Block = zeros(4,4);
    for m = 1:4
        for n = m:4
            I = 0;
            for iz = 1:length(zetas)
                zeta = zetas(iz);
                for it = 1:length(ts)
                    t = ts(it);

                    % smoothing maps and Duffy:
                    xi  = zeta.^alpha;
                    eta = 1 - t.^beta_e;
                    xiEta = xi .* eta;

                    % physical coords
                    x = mapTx(xi);
                    y = mapTy(xiEta);

                    % kernel piece Phi (pointwise)
                    r = abs(x - y);
                    z = kappa .* r;
                    % compute Phi = Cpref * besselk(nu, z) * r^nu with small-r handling
                    % here nu and Cpref are constant because s is constant in this helper
                    if r < tol
                        Phi_val = Phi_limit_const;
                    else
                        Phi_val = pref .* besselk(nu, z) .* (r .^ nu);
                    end

                    % basis values (element i at xi, element j at xiEta)
                    phi_i_x1 = 1 - xi;
                    phi_i_x2 = xi;
                    phi_j_y1 = 1 - xiEta;
                    phi_j_y2 = xiEta;

                    % support-limited cross-evals
                    t_i_y = (y - xi0) ./ h_i;
                    mask_i_y = (t_i_y >= 0) & (t_i_y <= 1) & (y >= left_p) & (y <= right_p);
                    phi_i_y1 = (1 - t_i_y) .* mask_i_y;
                    phi_i_y2 = (t_i_y) .* mask_i_y;

                    t_j_x = (x - xj0) ./ h_j;
                    mask_j_x = (t_j_x >= 0) & (t_j_x <= 1) & (x >= left_p) & (x <= right_p);
                    phi_j_x1 = (1 - t_j_x) .* mask_j_x;
                    phi_j_x2 = (t_j_x) .* mask_j_x;

                    psi_x_1 = phi_i_x1; psi_x_2 = phi_i_x2;
                    psi_x_3 = phi_j_x1; psi_x_4 = phi_j_x2;

                    psi_y_1 = phi_i_y1; psi_y_2 = phi_i_y2;
                    psi_y_3 = phi_j_y1; psi_y_4 = phi_j_y2;

                    switch m
                        case 1, psi_m_x = psi_x_1; psi_m_y = psi_y_1;
                        case 2, psi_m_x = psi_x_2; psi_m_y = psi_y_2;
                        case 3, psi_m_x = psi_x_3; psi_m_y = psi_y_3;
                        case 4, psi_m_x = psi_x_4; psi_m_y = psi_y_4;
                    end
                    switch n
                        case 1, psi_n_x = psi_x_1; psi_n_y = psi_y_1;
                        case 2, psi_n_x = psi_x_2; psi_n_y = psi_y_2;
                        case 3, psi_n_x = psi_x_3; psi_n_y = psi_y_3;
                        case 4, psi_n_x = psi_x_4; psi_n_y = psi_y_4;
                    end

                    diff_m = psi_m_x - psi_m_y;
                    diff_n = psi_n_x - psi_n_y;

                    integrand_val = hcomb .* (zeta .^ pz) .* (t .^ pt) ./(2-t.^beta_e).^(2*nu)  ...
                        .* (diff_m .* diff_n) .* Phi_val;

                    I = I + (wz(iz) * wt(it)) * integrand_val;
                end
            end
            Block(m,n) = outerPref * I;
            if n~= m
                Block(n,m) = Block(m,n);
            end
        end
    end
    return
end
end



%%
function Block = compute_local_block_var_bounds(xi0, xi1, xj0, xj1, kappa, s_fun, s_bar, left_p, right_p, caseFlag, Q_ident_adj, Q_far)
% Variable-s helper (identical / adjacent / far)
% Q_trans : number of Gauss points for zeta and t on [0,1]

h_i = xi1 - xi0;
h_j = xj1 - xj0;

alpha = 1 / (3 - 2*s_bar);
beta_e = 1 / (2 - 2*s_bar);
outerPref = 2 * alpha * beta_e; %the 2 coming from int_0^1 int_0^1 = 2 int_0^1 int_0^x

tol = 1e-14;

% mapping as before
switch caseFlag
    case 'identical'
        mapTx = @(xi) xi0 + h_i .* xi;
        mapTy = @(xiEta) xj0 + h_j .* xiEta;
    case 'adjacent'
        if abs(xi1 - xj0) < 1e-14
            mapTx = @(xi) xi1 - h_i .* xi;
            mapTy = @(xiEta) xj0 + h_j .* xiEta;
        elseif abs(xj1 - xi0) < 1e-14
            mapTx = @(xi) xi0 + h_i .* xi;
            mapTy = @(xiEta) xj1 - h_j .* xiEta;
        else
            mapTx = @(xi) xi0 + h_i .* xi;
            mapTy = @(xiEta) xj0 + h_j .* xiEta;
        end
    otherwise
        mapTx = @(xi) xi0 + h_i .* xi;
        mapTy = @(xiEta) xj0 + h_j .* xiEta;
end

% ---------- Far case: tensor Gauss on physical elements (variable s) ----------
if strcmp(caseFlag, 'far')
    [qa, wa] = lgwt(Q_far, xi0, xi1);
    [qb, wb] = lgwt(Q_far, xj0, xj1);

    Block = zeros(4,4);
    for a = 1:length(qa)
        x = qa(a);
        tx = (x - xi0) / h_i;
        phi_x = [1 - tx; tx];
        s_x = s_fun(x);
        for b = 1:length(qb)
            y = qb(b);
            ty = (y - xj0) / h_j;
            phi_y = [1 - ty; ty];
            s_y = s_fun(y);

            beta_xy = 0.5 * (s_x + s_y);
            nu_local = 0.5 + beta_xy;
            Gm0 = gamma(-beta_xy);
            Cpref_local =  (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu_local) .* (kappa .^ nu_local) ./ abs(Gm0);
            r = abs(x - y);
            if r < tol
                gamma_val = Cpref_local .* (gamma(nu_local) .* 2.^(nu_local - 1) .* (kappa .^ (-nu_local))) .* (r .^ (-2 .* nu_local));
            else
                gamma_val = Cpref_local .* besselk(nu_local, kappa .* r) ./ (r .^ nu_local);
            end

            t_j_x = (x - xj0) ./ h_j;
            phi_j_x = [0;0];
            if (t_j_x >= 0) && (t_j_x <= 1) && (x >= left_p) && (x <= right_p)
                phi_j_x = [1 - t_j_x; t_j_x];
            end
            t_i_y = (y - xi0) ./ h_i;
            phi_i_y = [0;0];
            if (t_i_y >= 0) && (t_i_y <= 1) && (y >= left_p) && (y <= right_p)
                phi_i_y = [1 - t_i_y; t_i_y];
            end

            psi_x_vec = [phi_x(1); phi_x(2); phi_j_x(1); phi_j_x(2)];
            psi_y_vec = [phi_i_y(1); phi_i_y(2); phi_y(1); phi_y(2)];

            D = psi_x_vec - psi_y_vec;
            wprod = wa(a) * wb(b);
            Block = Block + (wprod * gamma_val) * (D * D');
        end
    end
    return;
end


% IDENTICAL: produce 2x2 block (faster & consistent with math)
if strcmp(caseFlag,'identical')
    Block = zeros(2,2);
    for m = 1:2
        for n = m:2
            I = 0.0;
            for iz = 1:length(zetas)
                zeta = zetas(iz);
                xi = zeta .^ alpha;
                for it = 1:length(ts)
                    t = ts(it);
                    eta = 1 - t .^ beta_e;
                    xiEta = xi .* eta;

                    x = mapTx(xi);
                    y = mapTy(xiEta);

                    s_x = s_fun(x);
                    s_y = s_fun(y);
                    beta_xy = 0.5 .* (s_x + s_y);
                    nu_local = 0.5 + beta_xy;

                    Gm = gamma(-beta_xy);
                    if ~isfinite(Gm)
                        error('Gamma(-beta) singular for beta=%g', beta_xy);
                    end
                    pref = one_over2pi .* (2 .^ nu_local) .* (kappa .^ nu_local) ./ abs(Gm);

                    r = abs(x - y);
                    if r < tol
                        Phi_val = one_over2pi .* (2 .^ (2 .* nu_local - 1)) .* gamma(nu_local) ./ abs(Gm);
                    else
                        z = kappa .* r;
                        Phi_val = pref .* besselk(nu_local, z) .* (r .^ nu_local);
                    end

                    % local bases at xi and y (support-limited)
                    phi_i_x1 = 1 - xi; phi_i_x2 = xi;
                    t_i_y = (y - xi0) ./ h_i;
                    mask_i_y = (t_i_y >= 0) & (t_i_y <= 1) & (y >= left_p) & (y <= right_p);
                    phi_i_y1 = (1 - t_i_y) .* mask_i_y;
                    phi_i_y2 = (t_i_y) .* mask_i_y;

                    switch m
                        case 1, psi_m_x = phi_i_x1; psi_m_y = phi_i_y1;
                        case 2, psi_m_x = phi_i_x2; psi_m_y = phi_i_y2;
                    end
                    switch n
                        case 1, psi_n_x = phi_i_x1; psi_n_y = phi_i_y1;
                        case 2, psi_n_x = phi_i_x2; psi_n_y = phi_i_y2;
                    end

                    diff_m = psi_m_x - psi_m_y;
                    diff_n = psi_n_x - psi_n_y;

                    % exponents (local beta_xy in pz and pt because of derivation)
                    pz = (2 .* s_bar - 2 .* beta_xy) .* alpha;
                    pt = (2 .* s_bar - 2 .* beta_xy) .* beta_e;
                    
                    hcomb = h_i .^ (1 - 2 .* beta_xy);  
                    integrand_val = hcomb .* (zeta .^ pz) .* (t .^ pt) .* (diff_m .* diff_n) .* Phi_val;
                    I = I + (wz(iz) * wt(it)) * integrand_val;
                end
            end
            Block(m,n) = outerPref * I;
            if n ~= m
                Block(n,m) = Block(m,n);
            end
        end
    end
    return
end

if strcmp(caseFlag, 'adjacent')
    Block = zeros(4,4);
    for m = 1:4
        for n = m:4
            I = 0;
            for iz = 1:length(zetas)
                zeta = zetas(iz);
                for it = 1:length(ts)
                    t = ts(it);

                    xi  = zeta.^alpha;
                    eta = 1 - t.^beta_e;
                    xiEta = xi .* eta;

                    x = mapTx(xi);
                    y = mapTy(xiEta);

                    % variable s and resulting nu/pref
                    s_x = s_fun(x);
                    s_y = s_fun(y);
                    beta_xy = 0.5 .* (s_x + s_y);
                    nu_local = 0.5 + beta_xy;
                    Gm = gamma(-beta_xy);
                    pref = one_over2pi .* (2 .^ nu_local) .* (kappa .^ nu_local) ./ abs(Gm);

                    % Phi (use small-r limit when needed)
                    r = abs(x - y);
                    z = kappa .* r;
                    if r < tol
                        % analytic Phi limit for local nu
                        Phi_val = one_over2pi .* (2 .^ (2 .* nu_local - 1)) .* gamma(nu_local) ./ abs(Gm);
                    else
                        Phi_val = pref .* besselk(nu_local, z) .* (r .^ nu_local);
                    end

                    % basis values
                    phi_i_x1 = 1 - xi; phi_i_x2 = xi;
                    phi_j_y1 = 1 - xiEta; phi_j_y2 = xiEta;

                    t_i_y = (y - xi0) ./ h_i;
                    mask_i_y = (t_i_y >= 0) & (t_i_y <= 1) & (y >= left_p) & (y <= right_p);
                    phi_i_y1 = (1 - t_i_y) .* mask_i_y;
                    phi_i_y2 = (t_i_y) .* mask_i_y;

                    t_j_x = (x - xj0) ./ h_j;
                    mask_j_x = (t_j_x >= 0) & (t_j_x <= 1) & (x >= left_p) & (x <= right_p);
                    phi_j_x1 = (1 - t_j_x) .* mask_j_x;
                    phi_j_x2 = (t_j_x) .* mask_j_x;

                    psi_x_1 = phi_i_x1; psi_x_2 = phi_i_x2;
                    psi_x_3 = phi_j_x1; psi_x_4 = phi_j_x2;
                    psi_y_1 = phi_i_y1; psi_y_2 = phi_i_y2;
                    psi_y_3 = phi_j_y1; psi_y_4 = phi_j_y2;

                    switch m
                        case 1, psi_m_x = psi_x_1; psi_m_y = psi_y_1;
                        case 2, psi_m_x = psi_x_2; psi_m_y = psi_y_2;
                        case 3, psi_m_x = psi_x_3; psi_m_y = psi_y_3;
                        case 4, psi_m_x = psi_x_4; psi_m_y = psi_y_4;
                    end
                    switch n
                        case 1, psi_n_x = psi_x_1; psi_n_y = psi_y_1;
                        case 2, psi_n_x = psi_x_2; psi_n_y = psi_y_2;
                        case 3, psi_n_x = psi_x_3; psi_n_y = psi_y_3;
                        case 4, psi_n_x = psi_x_4; psi_n_y = psi_y_4;
                    end

                    diff_m = psi_m_x - psi_m_y;
                    diff_n = psi_n_x - psi_n_y;

                    pz = (2 .* s_bar - 2 .* beta_xy) * alpha;
                    pt = (1 + 2 .* s_bar) * beta_e;
                    hcomb = h_i .^ (1 - 2 .* beta_xy);  
                    % note: here we use h^ (1 - 2 beta_xy) if you want exact local scaling

                    integrand_val = hcomb .* (zeta .^ pz) .* (t .^ pt)./ (2-t.^beta_e).^(2*nu_local) ...
                        .* (diff_m .* diff_n) .* Phi_val;

                    I = I + (wz(iz) * wt(it)) * integrand_val;
                end
            end
            Block(m,n) = outerPref * I;
            if n~= m
                Block(n,m) = Block(m,n);
            end
        end
    end
    return
end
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