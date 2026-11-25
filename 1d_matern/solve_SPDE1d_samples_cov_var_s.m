clc
clear;
close all;

if ~exist('export_fig-master', 'dir')
    url = 'https://github.com/altmany/export_fig/archive/refs/heads/master.zip';
    outfilename = websave([pwd,'/export_fig-master'],url);
    unzip('export_fig-master.zip')
end
addpath([pwd,'/export_fig-master'])


% Parameters
workers = 52;% how many workers you plan to use 
Q_far = 4;
Q_ident = 5;             % quadrature order for identical elements
Q_adj = 6;               % quadrature order for adjacent elements

fileExist = 0; %do I read fine matrices from existing files 1 or not 0
testcase = 4; % the test cases are from 1 to 5 (different s)
kappa = 2.5; %1; s
save_cov = 1; %save the samples covariance matrix to file 

edited = 0; % some of these s(x) are edited
if testcase == 4  
    is_s_const = 1; %if s is constant 1 otherwise 0
else
    is_s_const = 0;
end
power = 8;    
R_int = 3;  % interior domain = [-R_int, R_int]
R_ext = 4; % exterior domain = [-R_ext, R_ext]
d = 1; %only d= 1 allowed

n_samples = 1000; %number of Gaussian random fields
f  = @(x) ones(size(x)); %not going to be used

%set how you want the exterior mesh.
if abs(R_ext - R_int) > 10 
    %how many nodes in the left or right exterior interval
    N_out_scale = @(p) round(1.8^p) + min((2*R_ext)^2,300)*p; %2^p * (ex_right_p-R_int); %round(1.8^p)+100*p;
else
    %how many nodes in the left or right exterior interval
    N_out_scale = @(p) 2^p * (R_ext-R_int); %round(1.8^p)+100*p;
end
fprintf('N_total = %d\n',2^power*2*R_int + N_out_scale(power)*2)
%set seed
rng(100);
%%
% Constants
if testcase == 1
    if edited
        s_low = 0.65; s_bar = 0.85;
    else
        s_low = 0.35; s_bar = 0.85;
    end
    
    s = @(x) (x>=0) .* s_bar + s_low .* (x<0);
%     eps_sig = 0.02;
%     if edited
%         s = @(x) 0.65 + (0.8 - 0.65) ./ (1 + exp(-x ./ eps_sig));
%     else
%         s = @(x) 0.35 + (0.8 - 0.35) ./ (1 + exp(-x ./ eps_sig));
%     end
elseif testcase == 2
    if edited
        s_low = 0.65; s_bar = 0.85;
    else
        s_low = 0.35; s_bar = 0.85;
    end
    sigma = 0.3*R_int;   % controls bump width

    s = @(x) ...
        (abs(x) <= R_int) .* ...
        ( s_low + (s_bar - s_low) .* ...
          ( exp(-(x./sigma).^2) - exp(-(R_int/sigma)^2) ) ./ ...
          ( 1 - exp(-(R_int/sigma)^2) ) ) ...
      + (abs(x) > R_int) .* s_low;
  
elseif testcase == 3
    if edited
        y_start = 0.6705; y_end = 0.829; Amp = 0.05; n_z = 4;
    else
        y_start = 0.44075;  y_end = 0.7594; Amp = 0.15;  n_z = 4;
    end
    ems = (y_end - y_start)/(2*R_int);
    s = @(x) (x <= -R_int) .* y_start  ...
       + (x > -R_int & x < R_int) .* ( y_start + (y_end - y_start)/(2*R_int) .* (x+R_int) ...
                                 + Amp .* sin(n_z*pi*(x+R_int)/R_int) ) ...
       + (x >= R_int) .* y_end;

elseif testcase == 4 && is_s_const
    s = 0.85;
end


pool = gcp('nocreate');
if ~isempty(pool)
    if pool.NumWorkers ~= workers
        % Shut down existing pool if size is wrong
        delete(pool);
        pool = [];
    end
end

% Start new pool if needed
if isempty(pool)
    try
        parpool(workers);
    catch ME
        warning('Could not start parpool with %d workers (%s). Running serial.', ...
                workers, ME.message);
    end
end


t2 = tic;

[x_interior, A_int,~, M_int]  = assemble_for_power_streamed(power, R_int, R_ext, ...
         N_out_scale, s, kappa,f,Q_ident, Q_adj, Q_far, is_s_const);
     
fprintf('Time for assembling = %.4f\n', toc(t2))     
     
% Cholesky decomposition: M_int = L * L'
L = chol(M_int, 'lower');


%% optional: show node ticks
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
%set the background of the figure to be white
set(0,'defaultfigurecolor',[1 1 1])


%
N_out =N_out_scale(power);
h_in = 2^(-power);
if N_out == 2^power * (R_ext-R_int)
    x_nodes = (-R_ext:h_in:R_ext);
else
    x_nodes_interior = (-R_int : h_in : R_int);
    [x_nodes_right, ~] = generate_smooth_mesh(R_int + h_in, R_ext, N_out , 'h0', h_in);
    x_nodes_left = -x_nodes_right(end:-1:1);
    x_nodes = [x_nodes_left, x_nodes_interior, x_nodes_right];
end
%

figure('Position',[300 200 1000 180]);
h = diff(x_nodes);
x_mid = 0.5*(x_nodes(1:end-1) + x_nodes(2:end));
ax = axes;

plot(x_mid, h, 'k.-', 'LineWidth',1.5);
ax = gca;                 
ax.FontSize = 17;

xlabel('$x$', 'fontsize', 20);
ylabel('$h(x)$','fontsize', 22);
set(gca,'YScale','log');   % CRUCIAL
xline(-R_int,'r--'); xline(R_int,'r--');
title('Non-uniform mesh: cell sizes','fontsize', 28);
grid on;


drawnow;                    % IMPORTANT: forces title to be laid out

ti = ax.TightInset;         % [left bottom right top]
ax.Position = [ ...
    ti(1), ...
    ti(2), ...
    1 - ti(1) - ti(3), ...
    1 - ti(2) - ti(4) ];


export_fig(sprintf('Figures/mesh_case%d.png',testcase), '-m2');

%%
t2 = tic;
U_samples = zeros(n_samples,length(x_interior));
parfor i = 1:n_samples
    Z = randn(length(x_interior), 1);
    % build noise vector and solve
    b = L * Z; %white noise
    % Solve the system (A_int) U_int = b
    U_samples(i,:) = A_int \ b;
end

fprintf('Sampling time = %.4f\n', toc(t2));

%%

% Set up the figure

h = 2^(-power);
x = (-R_int + h: h: R_int - h);  %interior domain 
N = length(x) + 1;
r = abs(x - x');  % Pairwise distances (|x - x'|)
z = kappa * r;
if ~is_s_const
    mean_s = integral(s, -R_ext, R_ext)/(2*R_ext);
    nu = 2*mean_s - d/2;
else
    nu = 2*s-0.5;
end
%%

mu = 1;

sigma2 = gamma(nu)/(gamma(nu+d/2) * (4*pi)^(d/2) * kappa^(2*nu) * mu^2);
C_matern = sigma2 * (2^(1 - nu) / gamma(nu)) * z.^nu .* besselk(nu, z);

% Handle r = 0 separately to avoid NaNs (K_nu(0) = Inf)
C_matern(r == 0) = sigma2; %use the approx of K_nu near zero

Ainv = inv(A_int);
C_AinvMAinvt = (Ainv * M_int) *Ainv';
C_AinvMAinvt  = mu.^2 .* C_AinvMAinvt;

if ~is_s_const && testcase == 1 && save_cov
    writematrix(C_AinvMAinvt, "Data/C_var_s.txt")
elseif is_s_const && s>0.5 && save_cov
    writematrix(C_AinvMAinvt, "Data/C_upper_s.txt")
elseif is_s_const && s<0.5 && save_cov
    writematrix(C_AinvMAinvt, "Data/C_lower_s.txt")
end
%%
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
%set the background of the figure to be white
set(0,'defaultfigurecolor',[1 1 1])

figure('Units', 'pixels', 'Position', [100 100 800 400]);
ns_plot = min(100, n_samples);              % In case n_samples < 100
idx = randperm(n_samples, ns_plot);         % Random unique indices
for k = 1:ns_plot
    plot(x_interior, U_samples(idx(k), :))
    hold on
end
hold off
ax = gca;                 
ax.FontSize = 16;    
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 30);
ylabel('$u(x)$', 'Interpreter', 'latex', 'FontSize', 30);
title(sprintf("100 simulated samples: Case %d, $\\kappa=%.2f$",testcase,kappa),...
        'FontSize', 34)
if ~is_s_const
    export_fig(sprintf('Figures/samples_var_s_k=%.3f_case%d_r=%.1f_R=%.1f.pdf',...
        kappa, testcase, R_int, R_ext), '-pdf', '-painters')
else
    export_fig(sprintf('Figures/samples_const_s=%.2f_k=%.3f_r=%.1f_R=%.1f.pdf',...
        s, kappa,  R_int, R_ext), '-pdf', '-painters')    
end


%%
figure('Position',[400 700 520 500]);
ax = axes;

[X,Y] = meshgrid(x,x);
surf(X, Y, C_AinvMAinvt, 'EdgeColor','none');
shading interp;
axis tight
view(155, 30);
colormap parula
ax.FontSize = 18;
if ~is_s_const
title(sprintf('$C_{s(x)}$: Case %d, $\\kappa=%0.2f$', ...
      testcase, kappa), 'FontSize', 37);
else
    title(sprintf('$C_{s}$: For $s=%.2f$, $\\kappa=%0.2f$', ...
      s, kappa), 'FontSize', 37);
end

drawnow;                    % IMPORTANT: forces title to be laid out

ti = ax.TightInset;         % [left bottom right top]
ax.Position = [ ...
    ti(1), ...
    ti(2), ...
    1 - ti(1) - ti(3), ...
    1 - ti(2) - ti(4) ];

if ~is_s_const
    export_fig(sprintf('Figures/cov3d_var_s_k=%.2f_case%d_r=%.1f_R=%.1f.png', ...
           kappa, testcase, R_int, R_ext), '-m2');
else
    export_fig(sprintf('Figures/cov3d_const_s=%.2f_k=%.3f_r=%.1f_R=%.1f.png', ...
           s, kappa, R_int, R_ext), '-m2');
end

%%
if ~is_s_const 
    x1 = linspace(-R_ext, R_ext, 2^8);
    figure('Units', 'pixels', 'Position', [100 100 500 500]);
    plot(x1,s(x1), 'LineWidth', 4)
    ax = gca;                 
    ax.FontSize = 24;
    title(sprintf("$s(x)$ - Case %d", testcase),'Interpreter', 'latex', 'FontSize',36 )
    % Force more ticks on x and y axes
    %xticks(min(x1):10:max(x1))  % e.g., every 10 units
    %xtickangle(45) 
    % Optional: show tick labels in a specific format
    ax.XAxis.TickLabelFormat = '%.1f';
    export_fig(sprintf('Figures/s_case%d.pdf', testcase), '-pdf', '-painters')
end
%%

left = N/4+1;
mid = N/2 + 1;
right = 3*N/4 + 1;


figure('Units', 'pixels', 'Position', [100 100 840 450]);
h1 = plot(x,C_AinvMAinvt(left,:), 'b', 'LineWidth', 4);
hold on
plot(x,C_matern(left,:), 'k--', 'LineWidth', 4)
hold on
h2 = plot(x,C_AinvMAinvt(mid,:), 'r', 'LineWidth', 4);
hold on
plot(x,C_matern(mid,:), 'k--', 'LineWidth', 4)
hold on
h3 = plot(x,C_AinvMAinvt(right,:), 'g', 'LineWidth', 4);
hold on
h4 = plot(x,C_matern(right,:), 'k--', 'LineWidth', 4);
lgd = legend([h1, h2, h3, h4], {'$C_s$ left pt.', ...
    '$C_s$ mid pt.', '$C_s$ right pt.', 'Matern-Cov'}, ...
    'NumColumns', 4, 'Location', 'North', 'FontSize', 28);
%lgd = legend([h1, h2, h3, h4], {'Samples Cov: Left Pt.', ...
%    'Samples Cov: Mid Pt.', 'Samples Cov: Right Pt.', 'Matern-Cov'}, 'Location', 'best', 'FontSize', 22);

max_c_left = max(max(C_matern(left,:)), max(C_AinvMAinvt(left,:)));
max_c_mid = max(max(C_matern(mid,:)), max(C_AinvMAinvt(mid,:)));
max_c_right = max(max(C_matern(right,:)), max(C_AinvMAinvt(right,:)));
max_c = max([max_c_left, max_c_mid, max_c_right]);
ylim([0, max_c*1.2])
ax = gca;                 
ax.FontSize = 26;
ylabel('Variance','FontSize',32)
xlabel('$x$','FontSize',32)
% Remove $ from str_latex
% Build a single string with \newline
if is_s_const
    tit = sprintf('Covariance comparison: $s= %.2f$, $\\kappa = %.2f$',...
    s, kappa);
else
    tit = sprintf('Covariance comparison: Case %d with $\\kappa = %.2f$',...
    testcase, kappa);
end

title(tit, 'Interpreter', 'latex', 'FontSize', 39)

drawnow;                    % IMPORTANT: forces title to be laid out

ti = ax.TightInset;         % [left bottom right top]
ax.Position = [ ...
    ti(1), ...
    ti(2), ...
    1 - ti(1) - ti(3), ...
    1 - ti(2) - ti(4) ];


if is_s_const
    export_fig(sprintf('Figures/cov_const_s_comp_s=%.2f_k=%.3f_r=%.1f_R=%.1f.png',...
        s, kappa,R_int, R_ext), '-m2');
else
    export_fig(sprintf('Figures/cov_var_s_comp_case%d_k=%.3f_r=%.1f_R=%.1f.png',...
        testcase, kappa, R_int, R_ext), '-m2');
end


%call plot_cov_comp if you have generaterd three covariance matrices in the
%data folder:
% plot_cov_comp('Data/C_lower_s.txt','Data/C_upper_s.txt', 'Data/C_var_s.txt',...
%     3, 8, 2, 3, 0.35, 0.85)

%%
function [x_interior, A_int,  F_int, M_int] = assemble_for_power_streamed( ...
    power, R_int, R_ext, N_out_scale, ...
    s, kappa, f, Q_ident, Q_adj, Q_far, is_s_const)

% ASSEMBLE_FOR_POWER_STREAMED
% Streamed, memory-friendly assembler (no arrayfun anywhere).
% Inputs:
%  - s (scalars or function handles).
%  - is_s_const indicates whether s is constant (true/false).
% Outputs:
%  - x_interior, A_int, M_int (interior nodes and matrices)

    N_out =N_out_scale(power);
    h_in = 2^(-power);
    if N_out == 2^power * (R_ext-R_int)
        x_nodes = (-R_ext:h_in:R_ext);
    else
        x_nodes_interior = (-R_int : h_in : R_int);
        [x_nodes_right, ~] = generate_smooth_mesh(R_int + h_in, R_ext, N_out , 'h0', h_in);
        x_nodes_left = -x_nodes_right(end:-1:1);
        x_nodes = [x_nodes_left, x_nodes_interior, x_nodes_right];
    end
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
            Phib(qq,:) = phi_linear(qb(qq), x0, x1, -R_int, R_int).';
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
    % -------------------------
    if is_s_const
        s_func = @(x) s;
    else
        s_func = s;
    end
    
    
   % Assembling S
    S = assemble_nonlocal_stiffness_final(x_nodes, s_func, s_bar, kappa, ...
            Q_ident, Q_adj, Q_far, -R_int, R_int);
    
% -------------------------
% Restrict to interior and return
% -------------------------

A = K + S;

interior_idx = find(x_nodes > -R_int & x_nodes < R_int);
A_int = A(interior_idx, interior_idx);
x_interior = x_nodes(interior_idx);
F_int = F(interior_idx);
M_int = M(interior_idx, interior_idx);

end


%% -------------------------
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


end



function phi = phi_linear(x, x0, x1, left_p, right_p)
    if x <= left_p || x >= right_p || x <= x0 || x >= x1
        phi = [0; 0];
    else
        phi = [(x1 - x)/(x1 - x0); 
               (x - x0)/(x1 - x0)];
    end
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
% GENERATE_SMOOTH_MESH  Create a smoothly graded 1D mesh of num_cells cells
%   [mesh_points, cell_sizes] = generate_smooth_mesh(x_initial, x_last, num_cells, ...)
% Optional name-value args:
%   'ratio' - target geometric ratio r (default 1.02)
%   'h0'    - force first cell size (h_1) to this value (overrides computed h0)
%   'min_cell_ratio' - fraction of average cell allowed for minimum (default 0.01)
%
% Ensures: cell_sizes are >= 0, monotone nondecreasing, mesh_points(end)==x_last,
% and distinct mesh points.

    % parse inputs
    p = inputParser;
    addParameter(p,'ratio',1.02,@(x)isnumeric(x) && x>0);
    addParameter(p,'h0',[],@(x)isnumeric(x) && x>0);
    addParameter(p,'min_cell_ratio',0.01,@(x)isnumeric(x) && x>0 && x<=1);
    parse(p,varargin{:});
    r_user = p.Results.ratio;
    h0_user = p.Results.h0;
    min_cell_ratio = p.Results.min_cell_ratio;

    if num_cells < 1
        error('num_cells must be >= 1');
    end

    L = x_last - x_initial;
    if L <= 0
        error('x_last must be greater than x_initial');
    end

    h_avg = L / num_cells;
    h_min_allowed = min_cell_ratio * h_avg;

    % If h0 not provided, attempt to read h_in from base workspace (convenience)
    if isempty(h0_user)
        try
            if evalin('base','exist(''h_in'',''var'')')
                h0_user = evalin('base','h_in');
            end
        catch
            % ignore; leave h0_user empty
        end
    end

    % Case A: h0 provided (force first cell to that size): solve for r >= 1
    if ~isempty(h0_user)
        h0 = h0_user;
        % If trivial uniform desired:
        if abs(h0 - h_avg) < eps(max(1,abs(h_avg)))
            r = 1.0;
        else
            % Solve for r >= 1 satisfying h0*(r^n -1)/(r-1) = L
            r = solve_ratio_for_h0(L, num_cells, h0, 1.000001, max(1.001, r_user));
            % if solver returned <1, force to 1
            if r < 1
                r = 1.0;
            end
        end

    else
        % Case B: h0 not provided -> compute from ratio r (user-specified or default)
        r = max(1.0, r_user);
        if abs(r - 1.0) < 1e-12
            h0 = h_avg;
        else
            h0 = L * (r - 1) / (r^num_cells - 1);
            % If h0 too small compared to allowed min, adjust r toward 1 (bisection)
            if h0 < 0 || (h0 * (r^(num_cells-1)) < h_min_allowed)
                % find safe ratio in (1, r] producing h_min >= h_min_allowed
                r = find_safe_ratio_bisection(L, num_cells, h_min_allowed, 1.000001, max(r,1.001));
                if abs(r - 1.0) < 1e-12
                    h0 = L / num_cells;
                else
                    h0 = L * (r - 1) / (r^num_cells - 1);
                end
            end
        end
    end

    % Build cell sizes with geometric growth and enforce monotone nondecreasing
    if abs(r - 1.0) < 1e-12
        cell_sizes = repmat(h0, 1, num_cells);
    else
        cell_sizes = h0 * r.^(0:num_cells-1);
    end

    % If due to rounding the sum differs, adjust the last cell to hit x_last exactly
    mesh_points = x_initial + [0, cumsum(cell_sizes)];
    % enforce exact endpoint
    mesh_points(end) = x_last;
    cell_sizes(end) = mesh_points(end) - mesh_points(end-1);

    % Ensure monotonic nondecreasing cell sizes (if small numerical dip occurs, correct)
    for i = 2:numel(cell_sizes)
        if cell_sizes(i) + 1e-12 < cell_sizes(i-1)
            cell_sizes(i) = max(cell_sizes(i-1)*(1+1e-8), cell_sizes(i)); % enforce nondecreasing
            mesh_points(i+1:end) = mesh_points(i) + cumsum(cell_sizes(i:end));
        end
    end
    % Final safety: make sure all points are distinct
    if min(diff(mesh_points)) <= eps(max(abs([x_initial,x_last]))) * 100
        % fallback: uniform partition
        mesh_points = linspace(x_initial, x_last, num_cells+1);
        cell_sizes  = diff(mesh_points);
        warning('Generated mesh had too-small spacing; falling back to uniform exterior mesh.');
    end
end

%% Helper: solve for r >=1 given h0, n and L using bisection
function r = solve_ratio_for_h0(L, n, h0, r_low, r_high)
    % Expand r_high until sum >= L (safe bracketing)
    max_expand = 60;
    for k=1:max_expand
        S = geom_sum(h0, r_high, n);
        if S >= L
            break;
        end
        r_high = r_high * 1.5; % expand upper bound
    end
    % If still not bracketed, set r=1 and return (fallback)
    if geom_sum(h0, r_high, n) < L
        r = 1.0;
        return;
    end

    tol = 1e-10;
    for iter = 1:80
        r_mid = 0.5*(r_low + r_high);
        S_mid = geom_sum(h0, r_mid, n);
        if abs(S_mid - L) < tol*L
            r = r_mid;
            return;
        end
        if S_mid < L
            r_low = r_mid;
        else
            r_high = r_mid;
        end
        if abs(r_high - r_low) < 1e-12
            break;
        end
    end
    r = 0.5*(r_low + r_high);
end

%% Helper: geometric series partial sum S = h0*(r^n - 1)/(r - 1) (handle r~1)
function S = geom_sum(h0, r, n)
    if abs(r - 1.0) < 1e-12
        S = h0 * n;
    else
        % guard against overflow for large r^n
        S = h0 * (r^n - 1) / (r - 1);
    end
end

%% Helper: find safe ratio in (1, r_max] that respects min cell size
function r_safe = find_safe_ratio_bisection(L, n, h_min_target, r_low, r_high)
    % Ensure r_low < r_high and both >1
    r_low = max(r_low, 1.000001);
    r_high = max(r_high, r_low*1.001);
    max_iter = 80;
    tol = 1e-10;
    for it = 1:max_iter
        r_mid = 0.5*(r_low + r_high);
        % compute h0 for this r_mid
        if abs(r_mid - 1.0) < 1e-12
            h0 = L / n;
        else
            h0 = L * (r_mid - 1) / (r_mid^n - 1);
        end
        % compute minimum cell size (first or last depending on growth direction)
        h_min = h0; % for r>=1 the first cell is smallest
        if h_min < h_min_target
            % need larger minimum => move ratio toward 1 (decrease r_mid)
            r_high = r_mid;
        else
            % min is large enough => can increase r to allow more grading
            r_low = r_mid;
        end
        if abs(r_high - r_low) < tol
            break;
        end
    end
    r_safe = 0.5*(r_low + r_high);
end

function [bad_x_num, bad_x] = plot_cov_comp(lower,upper, var, r, power,...
    kappa_low, kappa_up, s_low, s_up)
left_p = -r;
right_p = r;
d=1;
nu_low = (s_low - 0.25)*2;
nu_up = (s_up - 0.25) * 2;


kappa_var = (kappa_low+kappa_up)/2;

h = 2^(-power);
x = (left_p+h:h:right_p-h);  % Extended domain
N = length(x) + 1;
C_low = readmatrix(lower);
C_upper = readmatrix(upper);
C_var = readmatrix(var);
left = N/4+1;
window = N/2+1;
right = 3*N/4+1;

if ~exist('export_fig-master', 'dir')
    url = 'https://github.com/altmany/export_fig/archive/refs/heads/master.zip';
    outfilename = websave([pwd,'/export_fig-master'],url);
    unzip('export_fig-master.zip')
end
addpath([pwd,'/export_fig-master'])



set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
%set the background of the figure to be white
set(0,'defaultfigurecolor',[1 1 1])
%%
fontsize_title = 36;
ticks_size = 22;
labels_size = 28;
legend_font = 28;

figure('Units', 'pixels', 'Position', [100 100 650 550]);
left_interval = 1:N-1; %(left-50:left+50);
x_range = x(left_interval);
leg1= sprintf('$s=\\underline{s}=%.2f,\\, \\nu=%.2f,\\, \\kappa = %.3f$',s_low, nu_low, kappa_low);
plot(x_range,C_low(left, left_interval), 'b', 'LineWidth', 4)
hold on
leg2 = sprintf('$s=\\overline{s}=%.2f,\\, \\nu=%.2f,\\, \\kappa = %.3f$',s_up, nu_up, kappa_up);
plot(x_range ,C_upper(left,left_interval), 'r', 'LineWidth', 4)
hold on
leg3 = sprintf('$s(x)=\\underline{s}\\chi_{[%d,0]}+\\overline{s} \\chi_{(0,%d]},\\, \\kappa = %.3f$',left_p, right_p, kappa_var);
plot(x_range, C_var(left,left_interval), 'k', 'LineWidth', 4)
hold off
max_c = max(C_low(left,:));
ylim([0, max_c*1.33])
ax = gca;                 
ax.FontSize = ticks_size;
xlabel('$x$','FontSize',labels_size)
ylabel('Variance','FontSize',labels_size)
legend('show',{leg1, leg2, leg3},'Interpreter','latex','FontSize',legend_font);
title(sprintf('Covariance comparison at $x=%.1f$', x(left)) , 'FontSize',fontsize_title)
export_fig(sprintf('Figures/left_cov_comp_level%d_case1.pdf', power), '-pdf', '-painters')


figure('Units', 'pixels', 'Position', [200 100 650 550]);
mid_interval = 1:N-1;%(mid-50:mid+50);
x_range = x(mid_interval);
plot(x_range,C_low(window,mid_interval), 'b', 'LineWidth', 4)
hold on
plot(x_range,C_upper(window,mid_interval), 'r', 'LineWidth', 4)
hold on
plot(x_range,C_var(window,mid_interval), 'k', 'LineWidth', 4)
hold off
max_c = max(C_low(window,:));
ylim([0, max_c*1.38])
ax = gca;                 
ax.FontSize = ticks_size;
xlabel('$x$','FontSize',labels_size)
ylabel('Variance','FontSize',labels_size)
legend('show',{leg1, leg2, leg3},'Interpreter','latex','FontSize',legend_font);
title(sprintf('Covariance comparison at $x=%.1f$', x(window)), 'FontSize',fontsize_title)
export_fig(sprintf('Figures/middle_cov_comp_level%d_case1.pdf', power), '-pdf', '-painters')



figure('Units', 'pixels', 'Position', [300 100 650 550]);
right_interval = 1:N-1; %(right-50:right+50);
x_range = x(right_interval);
plot(x_range,C_low(right,right_interval), 'b', 'LineWidth', 4)
hold on
plot(x_range,C_upper(right,right_interval), 'r', 'LineWidth', 4)
hold on
plot(x_range,C_var(right,right_interval), 'k', 'LineWidth', 4)
hold off
max_c = max(C_low(right,:));
ylim([0, max_c*1.38])
ax = gca;                 
ax.FontSize = ticks_size;
xlabel('$x$','FontSize',labels_size)
ylabel('Variance','FontSize',labels_size)
legend('show',{leg1, leg2, leg3},'Interpreter','latex','FontSize',legend_font);
title(sprintf('Covriance comparison at $x=%.1f$', x(right)), 'FontSize',fontsize_title)
export_fig(sprintf('Figures/right_cov_comp_level%d_case1.pdf', power), '-pdf', '-painters')


%%

[X, Y] = meshgrid(x,x);


% Set common color limits
Z1 = C_low - C_var;
Z2 = C_var - C_upper;

% Set common color limits
allZ = [Z1(:); Z2(:)];
cmin = min(allZ);
cmax = max(allZ);

figure
set(gcf,'Position',[400 700 700 500]);
subplot(1,2,1)
axes.SortMethod='ChildOrder';
surf(X, Y, Z1, 'EdgeColor','none')
shading interp; axis tight square
caxis([cmin cmax])
colormap parula
view(150, 30)
ax = gca;                 
ax.FontSize = 16;
title('$C_{\underline{s}} - C_{s(x)}$','FontSize',28)

subplot(1,2,2)
axes.SortMethod='ChildOrder';
surf(X, Y, Z2, 'EdgeColor','none')
shading interp; axis tight square
caxis([cmin cmax])
colormap parula
view(150, 30)
ax = gca;                 
ax.FontSize = 16;
title('$C_{s(x)} - C_{\overline{s}}$', 'FontSize',28 )
% Shared colorbar
cb = colorbar('Position',[0.93 0.1 0.02 0.8]); % manually place right side

export_fig(sprintf('Figures/cov_comp3d_level%d_case1.png', power), '-m2'); 
%%
%Check if C_low(z,.) > C_var(z,.) > C_upper(z,.) in a small neighborhod of
%z for every z in the domain
nNodes = N;
failCells = cell(nNodes,1);
bad_flag = false(nNodes,1);
small_window = 2;
for p = 1:nNodes - 1
    % build clipped mid-interval of indices
    window = max(1, p-small_window) : min(nNodes-1, p+small_window);

    % extract the three vectors (row p, columns mid)
    a = C_low(p, window);    % expected > var
    b = C_var(p, window);    % expected between low and upper
    c = C_upper(p, window);  % expected < var

    % elementwise check (also guard against NaNs)
    valid_mask = ~(isnan(a) | isnan(b) | isnan(c));
    cmp_mask = (a > b) & (b > c);     % logical vector same length as mid

    % positions in mid that fail (either NaN or inequality fails)
    fail_positions = window(~(valid_mask & cmp_mask));  

    if ~isempty(fail_positions)
        bad_flag(p) = true;
        failCells{p} = fail_positions;
    end
end

% collect results
bad_idx = find(bad_flag);

% optional: map to x coordinates if x exists
if exist('x','var') && numel(x) == nNodes
    bad_x = x(bad_idx);
else
    bad_x = [];
end

bad_x_num = numel(bad_idx);
% Display short summary
fprintf('Checked %d points. %d points failed the ordering check.\n', nNodes, numel(bad_idx));
end

