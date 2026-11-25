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
power = 10;
N = 2^power;
left_p = -30;
right_p = 30;
ex_left_p = left_p + -1000;
ex_right_p = right_p +1000;

save_C = 0;
d = 1;  % Dimension
nu = 0.5; %0.5, 1.1
s = nu/2 + d/4;%when nu=0.2, s=0.35, when nu=0.5, s=0.5, when nu=1, s=3/4
kappa = 0.1; 
if save_C
    if s>0.5
        file_name = "C_upper_s";
        rho = 3; 
    elseif s<= 0.5
        file_name = "C_lower_s";
        rho = 7;
    end
    kappa = sqrt(8*nu)/rho;
end
alpha = d/2+s;

n_samples = 1000;
tau2 = 1; %gamma(nu)/(gamma(nu+d/2) * (4*pi)^(d/2) * kappa^(2*nu));
sigma2 = gamma(nu)/(gamma(nu+d/2) * (4*pi)^(d/2) * kappa^(2*nu) * tau2);

epsilon = 1e-10; % Small cutoff

          % Quadrature points for near and far field

% Constants
C1 = 1/2 * (2^(1 - (d - 2 * s)/2)) / (pi^(d/2) * abs(gamma(-s))) * kappa^alpha;
%C1 = 2 * 2^(2*s) * gamma(d/2+s) / (pi^(d/2) * abs(gamma(-s))) * kappa^alpha;
C2 = gamma(alpha) / 2 * (2 / kappa)^alpha;



%%
% --- given / existing values (example) ---
% power, N_in, h_in already defined in your script
% left_p, right_p, ex_left_p, ex_right_p defined
% N_out defined (e.g. N_out = 10*power);

N_in       = 2^power;
h_in       = 1 / N_in;           % interior step size
N_out      = 10 * power;         % number of cells in each outer interval

% Choose control modes:
% mode: 'fit' (solve for r keeping first width = h_in and filling L)
%       'ratio' (specify h_last / h_first via val)
%       'r' (specify per-step growth factor r)
mode_left  = 'ratio'; val_left  = 20;   % left outer: h_last ≈ val_left * h_first
mode_right = 'ratio'; val_right = 20; % right outer: h_last ≈ val_right * h_first
% -------------------------------------------------------------------------

%% interior nodes (uniform)
interior_nodes = linspace(left_p, right_p, N_in+1);  % edges include both ends

%% LEFT outer: interval [ex_left_p, left_p - h_in]
left_outer_right_edge = left_p - h_in;   % rightmost outer node (touches interior)
L_left = left_outer_right_edge - ex_left_p;

if L_left <= 0 || N_out <= 0
    left_outer_nodes = [];
    info_left = struct('widths',[],'r',NaN,'scaled',false);
else
    % compute widths starting at the interior (first width = h_in) and growing outward
    [widths_from_interior, r_left, scaled_left] = geom_widths_control(h_in, N_out, L_left, mode_left, val_left);
    % widths_from_interior is ordered: [w_1 (adjacent to interior), w_2, ..., w_N]
    % to place nodes left->right, reverse them:
    widths_leftToRight = fliplr(widths_from_interior);
    left_outer_nodes = ex_left_p + cumsum(widths_leftToRight);
    left_outer_nodes(end) = left_outer_right_edge; % ensure exact joining (numerical)
    info_left = struct('widths',widths_from_interior,'r',r_left,'scaled',scaled_left);
end

%% RIGHT outer: interval [right_p + h_in, ex_right_p]
right_outer_left_edge = right_p + h_in;  % leftmost outer node (touches interior)
L_right = ex_right_p - right_outer_left_edge;

if L_right <= 0 || N_out <= 0
    right_outer_nodes = [];
    info_right = struct('widths',[],'r',NaN,'scaled',false);
else
    % compute widths starting at interior and growing outward (left->right)
    [widths_from_interior_R, r_right, scaled_right] = geom_widths_control(h_in,...
        N_out, L_right, mode_right, val_right);
    % widths_from_interior_R is ordered: [w_1 (adjacent to interior), ...]
    widths_leftToRight_R = widths_from_interior_R; % already left->right from interior outward
    right_outer_nodes = right_outer_left_edge + cumsum(widths_leftToRight_R);
    right_outer_nodes(end) = ex_right_p;
    info_right = struct('widths',widths_from_interior_R,'r',r_right,'scaled',scaled_right);
end

%% assemble x_nodes (monotone increasing)
x_nodes = [left_outer_nodes, interior_nodes, right_outer_nodes];
[x_nodes, ia] = unique(x_nodes, 'stable');  % remove duplicates at joins if any


%%

% Connectivity (mapping of global degrees of freedom to local elements)
N = length(x_nodes)-1;

interior = find(x_nodes >= left_p & x_nodes <= right_p);  % Indices for the interior points


% Connectivity (mapping of global degrees of freedom to local elements)
nodes = [1:N; 2:N+1]';

t1 = tic;
% Preallocate cells for local Mass and force
K_local_cells = cell(N, 1);  % Local Mass matrices, size (2, 2)
for e = 1:N
    K_local_cells{e} = zeros(2, 2);
end


% Assembly - local Mass matrix
parfor e = 1:N
    xi0 = x_nodes(nodes(e, 1));
    xi1 = x_nodes(nodes(e, 2));

    % Initialize local Mass
    Ke = zeros(2, 2);

    [gauss_xi, gauss_w] = lgwt(3, xi0, xi1);
    % Quadrature integration for local Mass 
    for q = 1:3
        x_phys = gauss_xi(q);
        phi_vals = phi_linear(x_phys, xi0, xi1, left_p, right_p);  % Basis function values

        % Local Mass matrix (kappa^(2s) term)
        Ke = Ke + gauss_w(q) * kappa^(2*s) * (phi_vals * phi_vals');
    end

    % Store the local Mass
    K_local_cells{e} = Ke;
end

% Assemble global K from local contributions
K = zeros(N+1, N+1);
for e = 1:N
    K(nodes(e, :), nodes(e, :)) = K(nodes(e, :), nodes(e, :)) + K_local_cells{e};
end


%% Assembly - Nonlocal term 
S = zeros(N+1,N+1);
parfor i = 1:N
    S_temp = zeros(N+1, N+1);
    xi0 = x_nodes(i);
    xi1 = x_nodes(i+1);
    glob_i = nodes(i,:);
    [qi, wi] = lgwt(9, xi0, xi1);

    for j = 1:N
        glob_j = nodes(j,:);
        xj0 = x_nodes(j);
        xj1 = x_nodes(j+1);

        % Check element adjacency
        adjacent = abs(i - j) <= 1;
        if adjacent
            [qi, wi] = lgwt(14, xi0, xi1);
            [qj, wj] = lgwt(15, xj0, xj1);
        else
            [qj, wj] = lgwt(9, xj0, xj1);
        end

        for q = 1:length(qi)
            x_i = qi(q);

            for l = 1:length(qj)
                x_j = qj(l);
                r = abs(x_i - x_j);

                % Basis function values
                phi_i_x = phi_linear(x_i, xi0, xi1, left_p, right_p);  % [2x1]
                phi_i_y = phi_linear(x_j, xi0, xi1, left_p, right_p);  % [2x1]
                
                % Element j's basis functions at x_i and x_j
                phi_j_x = phi_linear(x_i, xj0, xj1, left_p, right_p);  % [2x1]
                phi_j_y = phi_linear(x_j, xj0, xj1, left_p, right_p);  % [2x1]
                phi_i = [phi_i_x; phi_j_x];
                phi_j = [phi_i_y; phi_j_y]; % [4x1]
                % Compute differences
                diff = phi_i - phi_j;  % [4x1]


                % Outer product to get 2x2 matrix
                gmat = 4 * (diff * diff');  % [4x4]
                % Kernel computation
                if r < epsilon
                    % PV regularization term [2x2 matrix]
%                     grad_term = (grad_phi' * grad_phi) * r^(2 - 2*alpha);
%                     kernel = C1*(besselk(alpha, kappa*r)/r^alpha - C2 * grad_term);
                    kernel = C1*C2/r^(2*alpha);
                else
                    % Standard kernel [scalar]
                    kernel = C1*besselk(alpha, kappa*r)/r^alpha;
                end
                %kernel = C1*besselk(alpha, kappa*r)/r^alpha;
                % Compute full 2x2 contribution matrix
                weight = wi(q) * wj(l);
                contribution = weight * kernel .* gmat;  % Element-wise multiply

                % Add to global matrix
                glob = [glob_i; glob_j]; % [4x1]
                for loc_i = 1:4
                    for loc_j = 1:4
                        row = glob(loc_i);
                        col = glob(loc_j);
                        S_temp(row, col) = S_temp(row, col) + contribution(loc_i, loc_j);
                    end
                end
            end
        end

    end
    S = S + S_temp;  % Accumulate worker results
end

time_assembly = toc(t1);




%% Solve only for interior points
t2 = tic;

A = K + S;
disp(size(A(interior, interior)));
%     U(interior) = A(interior, interior) \ F(interior);


% Scale K to obtain mass matrix M
M = K / kappa^(2*s);

% Extract the interior portion of the mass matrix
M_int = M(interior, interior);

% Cholesky decomposition: M_int = L * L'
L = chol(M_int, 'lower');

A_int = A(interior, interior);
%

U_samples = zeros(n_samples,length(interior));
for i = 1:n_samples
    Z = randn(length(interior), 1);
    % build noise vector and solve
    b = L * Z; %white noise
    % Solve the system (A_int) U_int = b
    U_samples(i,:) = A_int \ (b * (1/sqrt(tau2)));
end
time_sampling = toc(t2);
%%

% Set up the figure

N = 2^power;
h = 1/N;
x = linspace(left_p, right_p, N+1);  % Extended domain
r = abs(x - x');  % Pairwise distances (|x - x'|)
z = kappa * r;
C_matern = sigma2 * (2^(1 - nu) / gamma(nu)) * z.^nu .* besselk(nu, z);

% Handle r = 0 separately to avoid NaNs (K_nu(0) = Inf)
C_matern(r == 0) = sigma2; %use the approx of K_nu near zero
U_centered = U_samples - mean(U_samples, 1);  % mean along rows (per column)

% Compute empirical covariance matrix (k × k)
C_empirical = (U_centered' * U_centered) / (n_samples - 1);

diff_norm = norm(C_empirical - C_matern, 'fro');
fprintf('Frobenius norm of difference: %.4e\n', diff_norm);

rel_error = norm(C_empirical - C_matern, 'fro') / norm(C_matern, 'fro');
fprintf('Relative Frobenius error: %.4e\n', rel_error);

%%
Ainv = inv(A_int);
C_AinvMAinvt = (Ainv * M_int) *Ainv';

%%
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
%set the background of the figure to be white
set(0,'defaultfigurecolor',[1 1 1])

figure('Units', 'pixels', 'Position', [100 100 800 400]);
for i = 1:20:n_samples
    plot(x_nodes(interior), U_samples(i,:))
    hold on
end
ax = gca;                 
ax.FontSize = 16;    
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 28);
ylabel('$u$', 'Interpreter', 'latex', 'FontSize', 28);
title("Simulated samples", 'FontSize', 28)
export_fig(sprintf('Figures/samples_const_s=%.2f_k=%.2f.pdf', s, kappa), '-pdf', '-painters')


 
%%
left = N/4+1;
mid = N/2+1;
right = 3*N/4+1;
if save_C
    writematrix(C_AinvMAinvt, file_name)
end

%%
figure('Units', 'pixels', 'Position', [100 100 900 500]);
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
lgd = legend([h1, h2, h3, h4], {'Samples Cov: Left Pt.', ...
    'Samples Cov: Mid Pt.', 'Samples Cov: Right Pt.', 'Matern-Cov'}, 'NumColumns', 2, 'Location', 'best', 'FontSize', 22);
max_c = max(max(C_matern(right,:)), max(C_AinvMAinvt(right,:)));
ylim([0, max_c*1.27])
ax = gca;                 
ax.FontSize = 24;
ylabel("Variance", 'FontSize', 32)
xlabel("$x$", 'FontSize', 32)
title(sprintf('Covariance Comparison: $s=%.1f$, $\\kappa = %.1f$',s,kappa),...
    'Interpreter','latex','FontSize', 33)
export_fig(sprintf('Figures/cov_const_s_comparison=%.2f_k=%.2f.pdf',s, kappa), '-pdf', '-painters');

%%

figure('Units', 'pixels', 'Position', [300 150 900 300]);
t = tiledlayout(1, 3);

nx = size(C_matern,2);   % number of columns
ny = size(C_matern,1);   % number of rows

% Define the tick positions (indices in the matrix)
xticks_pos = round(linspace(1, nx, 10)); 
yticks_pos = round(linspace(1, ny, 10));

% Define the labels (your physical coordinates)


nexttile;
imagesc(C_matern); colorbar; axis square;
xticks(xticks_pos);
yticks(yticks_pos);
xticklabels(string(round(linspace(left_p, right_p, 10))));
yticklabels(string(round(linspace(left_p, right_p, 10))));
title('Mat\`ern Covariance Function', 'Interpreter','latex','FontSize', 18);
ax = gca;                 
ax.FontSize = 10;
xtickangle(45)
cl = caxis;  % same as clim in newer MATLAB versions

nexttile;
imagesc(C_AinvMAinvt); colorbar; axis square;
xticks(xticks_pos);
yticks(yticks_pos);
xticklabels(string(round(linspace(left_p, right_p, 10))));
yticklabels(string(round(linspace(left_p, right_p, 10))));
title('Samples Covariance','FontSize', 24);
ax = gca;                 
ax.FontSize = 10;
xtickangle(45)
caxis(cl);   % or clim(cl)


% nexttile;
% imagesc(abs(C_AinvMAinvt - C_matern)); colorbar; axis square;
% xticks(xticks_pos);
% yticks(yticks_pos);
% xticklabels(string(round(linspace(left_p, right_p, 10))));
% yticklabels(string(round(linspace(left_p, right_p, 10))));
% title('Absolute Difference', 'FontSize', 18);
% ax = gca;                 
% ax.FontSize = 10;
% xtickangle(45)

nexttile;
% Compute the difference matrix
Diff = abs(C_AinvMAinvt - C_matern);
% Build coordinate grids (so x/y correspond to your physical coordinates)
[X, Y] = meshgrid(linspace(left_p, right_p, size(Diff,1)), ...
                  linspace(left_p, right_p, size(Diff,2)));

% Plot as 3D surface
surf(X, Y, Diff, 'EdgeColor', 'none');  
colorbar;
axis square tight;
view(45, 40); % adjust azimuth and elevation angles for visibility
shading interp; % smooth shading
colormap jet; % or parula, jet, etc.

% Labels and ticks
xticks(xticks_pos);
yticks(yticks_pos);
xticklabels(string(round(linspace(left_p, right_p, 10))));
yticklabels(string(round(linspace(left_p, right_p, 10))));
title('Absolute Difference (3D View)', 'FontSize', 18);

ax = gca;
ax.FontSize = 10;
xtickangle(45);

% Optional lighting for depth
camlight headlight;
lighting phong;



%%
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