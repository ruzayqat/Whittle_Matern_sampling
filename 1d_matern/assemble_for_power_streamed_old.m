function [x_interior, A_int,  F_int] = assemble_for_power_streamed( ...
    power, left_p, right_p, ex_left_p, ex_right_p, ...
    N_out_scale, mode_left, val_left, mode_right, val_right, ...
    s, kappa, f, Q_ident_adj, Q_far, is_s_const)

% ASSEMBLE_FOR_POWER_STREAMED
% Streamed, memory-friendly assembler (no arrayfun anywhere).
% Inputs:
% %set how you want the exterior mesh.
% Modes:
%  'fit'   - solve for r so sum(widths)=L while first width is h0
%  'ratio' - val = desired h_last / h_first (then scale to fill L)
%  'r'     - val = desired per-step r (then scale to fill L)
%mode_left  = 'ratio'; val_left  = 10; 
%mode_right = 'ratio'; val_right = 10;
%how many nodes in the left or right exterior interval
%N_out_scale = @(p) round(1.8^p) + 300*p; %2^p * (ex_right_p-right_p); %round(1.8^p)+100*p;
% Outputs:
%  - x_interior, A_int, F_int (interior nodes and matrices)

    % -----------------------
    % Build mesh (interior + exterior)
    % -----------------------
    
    
    
    h_in = 2^(-power);
    interior_nodes = (left_p : h_in : right_p);
    N_out = N_out_scale(power);

    % LEFT outer nodes
    left_outer_right_edge = left_p - h_in;
    L_left = left_outer_right_edge - ex_left_p;
    if L_left <= 0 || N_out <= 0
        left_outer_nodes = [];
    else
        [widths_from_interior, ~, ~] = geom_widths_control(h_in, N_out, L_left, mode_left, val_left);
        widths_leftToRight = fliplr(widths_from_interior);
        left_outer_nodes = ex_left_p + cumsum(widths_leftToRight);
        left_outer_nodes(end) = left_outer_right_edge;
    end

    % RIGHT outer nodes
    right_outer_left_edge = right_p + h_in;
    L_right = ex_right_p - right_outer_left_edge;
    if L_right <= 0 || N_out <= 0
        right_outer_nodes = [];
    else
        [widths_from_interior_R, ~, ~] = geom_widths_control(h_in, N_out, L_right, mode_right, val_right);
        widths_leftToRight_R = widths_from_interior_R;
        right_outer_nodes = right_outer_left_edge + cumsum(widths_leftToRight_R);
        right_outer_nodes(end) = ex_right_p;
    end

    x_nodes = [left_outer_nodes, interior_nodes, right_outer_nodes];
    [x_nodes, ~] = unique(x_nodes, 'stable');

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

    for e = 1:N
        q   = elem_q_base{e};    % n_q x 1
        w   = elem_w_base{e};    % n_q x 1
        Phi = elem_phi_base{e};  % n_q x 2

        Ke = zeros(2,2);
        Fe = zeros(2,1);

        if is_s_const
            svals = s * ones(size(q));
        else
            svals = s(q(:));
        end
        temp = kappa.^(2 .* svals);         % n_q x 1

        % evaluate f at quad points (expect f to accept vector input)
        fq = f(q(:));                       % n_q x 1

        for qq = 1:length(w)
            p = Phi(qq,:)';                 % 2 x 1
            % mass-like contribution for K (weighted by temp)
            tmp = w(qq) * (p * p');        % 2 x 2
            Ke = Ke + temp(qq) * tmp;

            % element RHS contribution: integrate f * phi over element
            Fe = Fe + w(qq) * fq(qq) * p;  % 2 x 1
        end

        K_local{e} = Ke;
        F_local{e} = Fe;
    end

    % -------------------------
    % Assemble K and F (sparse) using element contributions
    % -------------------------
    % allocate element-wise containers
    K_rows_e = zeros(4, N); K_cols_e = zeros(4, N); K_vals_e = zeros(4, N);
    F_rows_e = zeros(2, N); F_vals_e = zeros(2, N);

    parfor e = 1:N
        Ke = K_local{e};
        Fe = F_local{e};

        g1 = e; g2 = e+1;
        % K assembly entries (same pattern as you used)
        K_rows_e(:,e) = [g1; g1; g2; g2];
        K_cols_e(:,e) = [g1; g2; g1; g2];
        K_vals_e(:,e) = [Ke(1,1); Ke(1,2); Ke(2,1); Ke(2,2)];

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
                glob = [glob_i, glob_j];      % 1x4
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
    interior_idx = find(x_nodes >= left_p & x_nodes <= right_p);
    A = K + S;
    A_int = A(interior_idx, interior_idx);
    x_interior = x_nodes(interior_idx);
    F_int = F(interior_idx);
end

%% -----------------------------------------------------
function Block = compute_local_block_const_bounds(xi0, xi1, xj0, xj1, kappa, sbar, s_bar, left_p, right_p, caseFlag, Q_ident_adj, Q_far)
% Constant-s helper (identical / adjacent / far)
% Now uses tensor-product Gauss on [0,1]^2 for the transformed branches
% Q_trans : number of Gauss points for zeta and t on [0,1]

h_i = xi1 - xi0;
h_j = xj1 - xj0;

% smoothing exponents (global supremum s_bar)
alpha = 1 / (3 - 2*s_bar);
beta_e = 1 / (2 - 2*s_bar);
outerPref = 2 / ((2 - 2*s_bar) * (3 - 2*s_bar));  % symmetry * alpha*beta_e combined

% constant beta/nu for this helper
beta_const = sbar;
nu = 0.5 + beta_const;

% smooth prefactor Cpref (d = 1)
Gm = gamma(-beta_const);
if ~isfinite(Gm)
    error('Gamma(-beta) singular for beta = %g', beta_const);
end
Cpref = (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu) .* (kappa .^ nu) ./ abs(Gm);

% finite limit of Phi = C * K_nu(kappa r) * r^nu as r -> 0
Phi_limit_const = (1 ./ (2 .* sqrt(pi))) .* (2 .^ (2 .* nu - 1)) .* gamma(nu) ./ abs(Gm);

% prepare mapping functions depending on caseFlag (identical/adjacent)
switch caseFlag
    case 'identical'
        mapTx = @(xi) xi0 + h_i .* xi;
        mapTy = @(xiEta) xj0 + h_j .* xiEta;
    case 'adjacent'
        if abs(xi1 - xj0) < 1e-12
            % shared vertex xi1 == xj0, put shared vertex at xi=0
            mapTx = @(xi) xi1 + (xi0 - xi1) .* xi;   % xi1 - h_i * xi
            mapTy = @(xiEta) xj0 + h_j .* xiEta;
        elseif abs(xj1 - xi0) < 1e-12
            mapTx = @(xi) xi0 + h_i .* xi;
            mapTy = @(xiEta) xj1 + (xj0 - xj1) .* xiEta;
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
            if (t_j_x > 0) && (t_j_x < 1) && (x > left_p) && (x < right_p)
                phi_j_x = [1 - t_j_x; t_j_x];
            end
            t_i_y = (y - xi0) / h_i;
            phi_i_y = [0;0];
            if (t_i_y > 0) && (t_i_y < 1) && (y > left_p) && (y < right_p)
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

Block = zeros(4,4);
for m = 1:4
    for n = 1:4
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
                    Phi_val = Cpref .* besselk(nu, z) .* (r .^ nu);
                end

                % basis values (element i at xi, element j at xiEta)
                phi_i_x1 = 1 - xi;
                phi_i_x2 = xi;
                phi_j_y1 = 1 - xiEta;
                phi_j_y2 = xiEta;

                % support-limited cross-evals
                t_i_y = (y - xi0) ./ h_i;
                mask_i_y = (t_i_y > 0) & (t_i_y < 1) & (y > left_p) & (y < right_p);
                phi_i_y1 = (1 - t_i_y) .* mask_i_y;
                phi_i_y2 = (t_i_y) .* mask_i_y;

                t_j_x = (x - xj0) ./ h_j;
                mask_j_x = (t_j_x > 0) & (t_j_x < 1) & (x > left_p) & (x < right_p);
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

                % exponents pz and pt (constant here because beta = sbar)
                pz = (2 .* s_bar - 2 .* beta_const) ./ (3 - 2 .* s_bar);  % scalar
                pt = (2 .* s_bar - 2 .* beta_const) ./ (2 - 2 .* s_bar);  % scalar
                hcomb = (h_i .^ (1 - 2 .* s_bar)); 

                integrand_val = hcomb .* (zeta .^ pz) .* (t .^ pt) .* (diff_m .* diff_n) .* Phi_val;

                I = I + (wz(iz) * wt(it)) * integrand_val;
            end
        end
        Block(m,n) = outerPref * I;
    end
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
outerPref = 2 / ((2 - 2*s_bar) * (3 - 2*s_bar));

tol = 1e-14;

% mapping as before
switch caseFlag
    case 'identical'
        mapTx = @(xi) xi0 + h_i .* xi;
        mapTy = @(xiEta) xj0 + h_j .* xiEta;
    case 'adjacent'
        if abs(xi1 - xj0) < 1e-12
            mapTx = @(xi) xi1 + (xi0 - xi1) .* xi;
            mapTy = @(xiEta) xj0 + h_j .* xiEta;
        elseif abs(xj1 - xi0) < 1e-12
            mapTx = @(xi) xi0 + h_i .* xi;
            mapTy = @(xiEta) xj1 + (xj0 - xj1) .* xiEta;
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
            if ~isfinite(Gm0)
                error('Gamma(-beta) singular for beta=%g at x=%g,y=%g', beta_xy, x, y);
            end
            Cpref_local = (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu_local) .* (kappa .^ nu_local) ./ abs(Gm0);

            r = abs(x - y);
            if r < tol
                gamma_val = Cpref_local .* (gamma(nu_local) .* 2.^(nu_local - 1) .* (kappa .^ (-nu_local))) .* (r .^ (-2 .* nu_local));
            else
                gamma_val = Cpref_local .* besselk(nu_local, kappa .* r) ./ (r .^ nu_local);
            end

            t_j_x = (x - xj0) ./ h_j;
            phi_j_x = [0;0];
            if (t_j_x > 0) && (t_j_x < 1) && (x > left_p) && (x < right_p)
                phi_j_x = [1 - t_j_x; t_j_x];
            end
            t_i_y = (y - xi0) ./ h_i;
            phi_i_y = [0;0];
            if (t_i_y > 0) && (t_i_y < 1) && (y > left_p) && (y < right_p)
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

% ---------- Transformed case (identical/adjacent): Gauss on [0,1]^2 ----------
[zetas, wz] = lgwt(Q_ident_adj, 0, 1);
[ts, wt]   = lgwt(Q_ident_adj, 0, 1);

Block = zeros(4,4);
for m = 1:4
    for n = 1:4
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
                pref = (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu_local) .* (kappa .^ nu_local) ./ abs(Gm);

                % Phi (use small-r limit when needed)
                r = abs(x - y);
                z = kappa .* r;
                if r < tol
                    % analytic Phi limit for local nu
                    Phi_val = (1 ./ (2 .* sqrt(pi))) .* (2 .^ (2 .* nu_local - 1)) .* gamma(nu_local) ./ abs(Gm);
                else
                    Phi_val = pref .* besselk(nu_local, z) .* (r .^ nu_local);
                end

                % basis values
                phi_i_x1 = 1 - xi; phi_i_x2 = xi;
                phi_j_y1 = 1 - xiEta; phi_j_y2 = xiEta;

                t_i_y = (y - xi0) ./ h_i;
                mask_i_y = (t_i_y > 0) & (t_i_y < 1) & (y > left_p) & (y < right_p);
                phi_i_y1 = (1 - t_i_y) .* mask_i_y;
                phi_i_y2 = (t_i_y) .* mask_i_y;

                t_j_x = (x - xj0) ./ h_j;
                mask_j_x = (t_j_x > 0) & (t_j_x < 1) & (x > left_p) & (x < right_p);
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

                pz = (2 .* s_bar - 2 .* beta_xy) ./ (3 - 2 .* s_bar);
                pt = (2 .* s_bar - 2 .* beta_xy) ./ (2 - 2 .* s_bar);
                hcomb = h_i .^ (1 - 2 .* beta_xy);  % note: here we use h^ (1 - 2 beta_xy) if you want exact local scaling
                % if you prefer universal h^(1-2*s_bar) use hcomb = h_i^(1-2*s_bar);

                integrand_val = hcomb .* (zeta .^ pz) .* (t .^ pt) .* (diff_m .* diff_n) .* Phi_val;

                I = I + (wz(iz) * wt(it)) * integrand_val;
            end
        end
        Block(m,n) = outerPref * I;
    end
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



%% ------------------- local functions -------------------
function [widths, r_out, scaled] = geom_widths_control(h0, Ncells, L, mode, val)
% GEOM_WIDTHS_CONTROL  geometric widths starting at the interior width h0.
% Outputs widths as a 1xNcells vector ordered from the interior outward:
%  widths = [w1 (adjacent to interior), w2, ..., wN]
% Modes:
%  'fit'   - solve for r so sum(widths)=L while first width is h0
%  'ratio' - val = desired h_last / h_first (then scale to fill L)
%  'r'     - val = desired per-step r (then scale to fill L)
%
% scaled == true means we applied a scaling so sum(widths)=L (first width changed).

scaled = false;
widths = [];
r_out = NaN;

tol = 1e-12;
if Ncells <= 0 || L <= 0 || h0 <= 0
    return;
end

avg = L / Ncells;

switch lower(mode)
    case 'fit'
        % If average is essentially h0, return uniform
        if abs(avg - h0) < 1e-14
            r = 1;
            widths = repmat(avg, 1, Ncells);
            r_out = r;
            return;
        end
        % Solve for r in: h0*(r^N - 1)/(r - 1) = L
        fun = @(r) h0 * (r.^Ncells - 1) ./ (r - 1) - L;
        r0 = max(1.0, avg/h0);
        try
            opts = optimset('TolX',1e-12,'Display','off');
            r = fzero(fun, r0, opts);
        catch
            r = NaN;
        end
        if ~(isfinite(r) && r > 0)
            % fallback approximate r
            r = max(1.0, (avg/h0)^(1/(max(1,Ncells-1))));
        end
        if abs(r - 1) < 1e-12
            widths = repmat(L / Ncells, 1, Ncells);
        else
            widths = h0 * r .^ (0:(Ncells-1));
            % small numerical correction (should be tiny)
            widths = widths * (L / sum(widths));
        end
        r_out = r;
        scaled = false; % conceptually we preserved h0 by solving for r (tiny numeric adjust ok)
        
    case 'ratio'
        h_ratio = val;
        if h_ratio <= 0
            error('h_ratio must be > 0 for mode ''ratio''');
        end
        if Ncells == 1
            widths = L;
            r_out = 1;
            return;
        end
        r = h_ratio^(1/(Ncells-1));
        widths = h0 * r .^ (0:(Ncells-1));
        S = sum(widths);
        if abs(S - L) > tol
            widths = widths * (L / S);
            scaled = true;
        end
        r_out = r;
        
    case 'r'
        r = val;
        if r <= 0
            error('r must be > 0 for mode ''r''');
        end
        widths = h0 * r .^ (0:(Ncells-1));
        S = sum(widths);
        if abs(S - L) > tol
            widths = widths * (L / S);
            scaled = true;
        end
        r_out = r;
        
    otherwise
        error('Unknown mode. Choose ''fit'', ''ratio'' or ''r''.');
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

