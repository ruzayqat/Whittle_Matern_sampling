% file: test_integral2_transformed.m
% usage: run the file (call test_integral2_transformed)

function test_integral2_transformed()
clc
% Compare integral2 vs tensor Gauss on the Duffy-transformed domain
% for identical and adjacent element pairs, constant/variable s(x).
% This version prints tables for entry(1,1) and entry(1,2) only. No plots.

%% --------------------- User parameters ---------------------
% Geometry: choose identical or adjacent examples
caseFlag = 'identical';   % 'identical' or 'adjacent'
% element endpoints (example)
xi0 = 0.0; xi1 = 2^(-11);
% if adjacent to the right: set xj0 = xi1, xj1 = xi1 + h (shared vertex)
if strcmp(caseFlag,'identical')
    xj0 = xi0; xj1 = xi1;
else
    % adjacent to the right (shared vertex at xi1 == xj0)
    xj0 = xi1; xj1 = xi1 + (xi1 - xi0);
end

h = xi1 - xi0;
kappa = 2.0;

% s: choose constant or variable
is_s_const = true;
s_const = 0.85;                % used if is_s_const==true
% variable s example (vectorized) - unused if is_s_const true
s_fun = @(x) 0.2 + 0.4 * ( (x - xi0) / (xi1 - xi0) ); % linear in element

% global supremum s_bar (must be >= beta(x,y) for smoothing)
if is_s_const
    s_bar = s_const;
else
    xsample = linspace(min(xi0,xj0), max(xi1,xj1), 101);
    s_bar = max(s_fun(xsample));
end

% normalization factor to use consistently in all branches
PAIR_FACTOR = 4;   % keep consistent across code

% integration / comparison settings
% Gauss orders to test (per dimension)
orders = [6 8 12 16 20 24 32 40];
% integral2 tolerances to test (we set AbsTol=RelTol)
tol_list = [1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12];

fprintf('caseFlag=%s, is_s_const=%d, s_bar=%.4g\n', caseFlag, is_s_const, s_bar);

%% ----------------- derived constants -----------------
h_i = xi1 - xi0;
h_j = xj1 - xj0;

alpha = 1 / (3 - 2 * s_bar);
beta_e = 1 / (2 - 2 * s_bar);
outerPref_noSym = 1 / ((3 - 2*s_bar) * (2 - 2*s_bar));
outerPref = PAIR_FACTOR * outerPref_noSym;  % multiply after integral over [0,1]^2

% if constant s compute constants for kernel
if is_s_const
    beta_const = s_const;
    nu_const = 0.5 + beta_const;
    Gm_const = gamma(-beta_const);
    if ~isfinite(Gm_const)
        error('Gamma(-beta_const) singular for beta_const=%g', beta_const);
    end
    Cpref_const = (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu_const) .* (kappa .^ nu_const) ./ abs(Gm_const);
    Phi_limit_const = (1 ./ (2 .* sqrt(pi))) .* (2 .^ (2 .* nu_const - 1)) .* gamma(nu_const) ./ abs(Gm_const);
end

% h-scaling scalar (use global s_bar)
hcomb_scalar = h_i .^ (1 - 2 * s_bar);

%% ----------------- Gauss (transformed) at different orders -----------------
norders = numel(orders);
entry11_gauss = zeros(norders,1);
entry12_gauss = zeros(norders,1);
time_gauss = zeros(norders,1);

for k = 1:norders
    N = orders(k);
    [zN, wzN] = lgwt(N, 0, 1);
    [tN, wtN] = lgwt(N, 0, 1);
    [Zk, Tk] = meshgrid(zN, tN);
    Wk = wzN(:) * wtN(:).';

    tstart = tic;
    BlockG = zeros(4,4);
    for m = 1:4
        for n = 1:4
            Fk = integrand_transformed(Zk, Tk, m, n);
            Ik = sum(sum(Wk .* Fk));
            BlockG(m,n) = outerPref * Ik;
        end
    end
    if k == norders
        BlockG_last = BlockG;   % finest Gauss result
    end

    time_gauss(k) = toc(tstart);
    entry11_gauss(k) = BlockG(1,1);
    entry12_gauss(k) = BlockG(1,2);
    fprintf('Gauss N=%2d done: entry11=%.12e, entry12=%.12e, time=%.3fs\n', N, entry11_gauss(k), entry12_gauss(k), time_gauss(k));
end

%% ----------------- integral2 at different tolerances -----------------
ntols = numel(tol_list);
entry11_int2 = zeros(ntols,1);
entry12_int2 = zeros(ntols,1);
time_int2 = zeros(ntols,1);

for k = 1:ntols
    tolval = tol_list(k);
    tstart = tic;
    BlockI = zeros(4,4);
    for m = 1:4
        for n = 1:4
            integrand_fn = @(zeta,t) integrand_transformed(zeta, t, m, n);
            I = integral2(integrand_fn, 0, 1, 0, 1, 'AbsTol', tolval, 'RelTol', tolval);
            BlockI(m,n) = outerPref * I;
        end
    end
    if k == ntols
        BlockI_last = BlockI;   % finest Gauss result
    end

    time_int2(k) = toc(tstart);
    entry11_int2(k) = BlockI(1,1);
    entry12_int2(k) = BlockI(1,2);
    fprintf('integral2 tol=%.0e done: entry11=%.12e, entry12=%.12e, time=%.3fs\n', tolval, entry11_int2(k), entry12_int2(k), time_int2(k));
end


%% -------- Absolute difference between Gauss and integral2 --------
AbsDiff = abs(BlockG_last - BlockI_last);

[maxDiff, idx] = max(AbsDiff(:));
[i_max, j_max] = ind2sub(size(AbsDiff), idx);

fprintf('\nAbsolute differences |Gauss - integral2| (using finest params):\n');
disp(AbsDiff);

fprintf('Maximum absolute difference = %.3e at entry (%d,%d)\n', ...
        maxDiff, i_max, j_max);

fprintf('Gauss value      = %.12e\n', BlockG_last(i_max,j_max));
fprintf('integral2 value  = %.12e\n', BlockI_last(i_max,j_max));

%% ----------------- Print comparison tables -----------------
fprintf('\nGauss results (transformed domain):\n');
fprintf('%8s %22s %22s %12s\n','N','entry(1,1)','entry(1,2)','time[s]');
for k = 1:norders
    fprintf('%8d %22.12e %22.12e %12.3f\n', orders(k), entry11_gauss(k), entry12_gauss(k), time_gauss(k));
end

fprintf('\nintegral2 results (transformed domain):\n');
fprintf('%12s %22s %22s %12s\n','tol','entry(1,1)','entry(1,2)','time[s]');
for k = 1:ntols
    fprintf('%12.1e %22.12e %22.12e %12.3f\n', tol_list(k), entry11_int2(k), entry12_int2(k), time_int2(k));
end

%% ----------------- Simple comparisons -----------------
% Compute relative differences between Gauss and integral2 by pairing closest parameter sizes:
% We'll compute for each Gauss N the relative diff to each integral2 tol and report the minimal diff.
fprintf('\nPairwise minimal relative differences (abs) between Gauss entries and integral2 entries\n');
fprintf('%6s %12s %12s\n','GaussN','min_rel_diff_entry11','min_rel_diff_entry12');
for i = 1:norders
    g11 = entry11_gauss(i);
    g12 = entry12_gauss(i);
    rels11 = abs((entry11_int2 - g11) ./ max(abs(g11), eps));
    rels12 = abs((entry12_int2 - g12) ./ max(abs(g12), eps));
    min11 = min(rels11);
    min12 = min(rels12);
    fprintf('%6d %12.3e %12.3e\n', orders(i), min11, min12);
end

%% ----------------- Done -----------------
fprintf('\nDone. Tables printed above. Inspect variables in workspace if needed.\n');

%% ================= Nested functions =================

    function val = integrand_transformed(zeta, t, m, n)
        % vectorized integrand on transformed variables (zeta,t in [0,1])
        % returns array same size as zeta and t
        xi = zeta .^ alpha;
        eta = 1 - t .^ beta_e;
        xiEta = xi .* eta;

        % map to physical x,y depending on caseFlag
        if strcmp(caseFlag,'identical')
            x = xi0 + h_i .* xi;
            y = xj0 + h_j .* xiEta;
        elseif strcmp(caseFlag,'adjacent')
            % shared vertex xi1 == xj0 (we assumed this orientation)
            if abs(xi1 - xj0) < 1e-12
                x = xi1 + (xi0 - xi1) .* xi;   % xi1 - h_i * xi
                y = xj0 + h_j .* xiEta;        % xj0 + h_j * xiEta
            elseif abs(xj1 - xi0) < 1e-12
                x = xi0 + h_i .* xi;
                y = xj1 + (xj0 - xj1) .* xiEta;
            else
                x = xi0 + h_i .* xi;
                y = xj0 + h_j .* xiEta;
            end
        else
            x = xi0 + h_i .* xi;
            y = xj0 + h_j .* xiEta;
        end

        % basis values at x (element i) and at x for phi_j
        phi_i_x1 = 1 - xi; phi_i_x2 = xi;
        % phi_j at xiEta
        phi_j_y1 = 1 - xiEta; phi_j_y2 = xiEta;

        % phi_i at y (map y back to i's local coord)
        t_i_y = (y - xi0) ./ h_i;
        mask_i_y = (t_i_y > 0) & (t_i_y < 1) & (y > xi0) & (y < xi1);
        phi_i_y1 = (1 - t_i_y) .* mask_i_y;
        phi_i_y2 = (t_i_y) .* mask_i_y;

        % phi_j at x (map x to j's local coord)
        t_j_x = (x - xj0) ./ h_j;
        mask_j_x = (t_j_x > 0) & (t_j_x < 1) & (x > xj0) & (x < xj1);
        phi_j_x1 = (1 - t_j_x) .* mask_j_x;
        phi_j_x2 = (t_j_x) .* mask_j_x;

        % assemble psi arrays
        psi_x_1 = phi_i_x1; psi_x_2 = phi_i_x2;
        psi_x_3 = phi_j_x1; psi_x_4 = phi_j_x2;

        psi_y_1 = phi_i_y1; psi_y_2 = phi_i_y2;
        psi_y_3 = phi_j_y1; psi_y_4 = phi_j_y2;

        % pick psi_m_x etc (elementwise; no shape-dependent branching)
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

        % compute Phi = C(x,y) * K_nu(kappa r) * r^nu (vectorized)
        r = abs(x - y);
        z = kappa .* r;

        if is_s_const
            % constant-s faster path
            Kvals = besselk(nu_const, z);    % scalar order over array
            Phi = Cpref_const .* Kvals .* (r .^ nu_const);
            maskSmall = (r < 1e-14);
            % elementwise replacement at small r
            Phi(maskSmall) = Phi_limit_const;
            beta_xy = beta_const * ones(size(r));
        else
            % variable-s path (nu varies); compute elementwise
            s_x = s_fun(x);
            s_y = s_fun(y);
            beta_xy = 0.5 .* (s_x + s_y);
            nu = 0.5 + beta_xy;

            % prefactor C(x,y)
            Gm = gamma(-beta_xy);
            pref = (1 ./ (2 .* sqrt(pi))) .* (2 .^ nu) .* (kappa .^ nu) ./ abs(Gm);

            % evaluate Bessel K with elementwise orders (arrayfun)
            z_col = z(:);
            nu_col = nu(:);
            Kcol = arrayfun(@(nu_i, z_i) besselk(nu_i, z_i), nu_col, z_col);
            Kvals = reshape(Kcol, size(z));

            Phi = pref .* Kvals .* (r .^ nu);

            % small-r elementwise replacement (no shape-dependent branching)
            maskSmall = (r < 1e-14);
            if any(maskSmall(:))
                b0 = beta_xy(maskSmall);
                nu0 = 0.5 + b0;
                Gm0 = gamma(-b0);
                Phi(maskSmall) = (1 ./ (2 .* sqrt(pi))) .* (2 .^ (2 .* nu0 - 1)) .* gamma(nu0) ./ abs(Gm0);
            end
        end

        % exponents pz, pt (pointwise via beta_xy)
        pz = (2 .* s_bar - 2 .* beta_xy) ./ (3 - 2 .* s_bar);
        pt = (2 .* s_bar - 2 .* beta_xy) ./ (2 - 2 .* s_bar);

        % h-scaling uses global s_bar scalar
        hcomb = hcomb_scalar;

        val = hcomb .* (zeta .^ pz) .* (t .^ pt) .* (diff_m .* diff_n) .* Phi;
    end

end
