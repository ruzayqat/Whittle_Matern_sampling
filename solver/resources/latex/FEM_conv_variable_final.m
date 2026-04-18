clear; close all;

%% User parameters and tuning knobs

%saving files need export_fig package
if ~exist('export_fig-master', 'dir')
    url = 'https://github.com/altmany/export_fig/archive/refs/heads/master.zip';
    outfilename = websave([pwd,'/export_fig-master'],url);
    unzip('export_fig-master.zip')
end
addpath([pwd,'/export_fig-master'])


workers = 52;% how many workers you plan to use 
Q_far = 15;
Q_ident = 14;             % quadrature order for identical elements
Q_adj = 15;               % quadrature order for adjacent elements

save_fine_matrices = 0;
fileExist = 0; %do I`````````````````````````````````````````````````````````` read fine matrices from existing files 1 or not 0
testcase = 5; % the test cases are from 1 to 5 (different s)
R_int = 3; % interior domain = [-R_int, R_int]
R_ext = 4;
kappa = 2; 
edited = 0; % some of these s(x) are edited
if testcase == 4 || testcase == 5 
    is_s_const = 1; %if s is constant 1 otherwise 0
else
    is_s_const = 0;
end
max_power = 8;          % reference (fine) mesh power
powers_to_run = 3:max_power-1;     % coarse meshes to compare to

d = 1; %only d= 1 allowed

n_samples = 1000; %number of Gaussian random fields
f  = @(x) ones(size(x)); %not going to be used

%set how you want the exterior mesh.
if abs(R_ext - R_int) > 10 
    %how many nodes in the left or right exterior interval
    N_out_scale = @(p) round(2^p) + min((2*R_ext)^2,1000)*p; %2^p * (ex_right_p-right_p); %round(1.8^p)+100*p;
else
    %how many nodes in the left or right exterior interval
    N_out_scale = @(p) 2^p * (R_ext-R_int); %round(1.8^p)+100*p;
end
%set seed
rng(100);

% s, alpha, C1, C2 definitions (unchanged)

if testcase == 1
    if edited
        s = @(x) (x>=0) .* 0.85 + 0.65 .* (x<0);
    else
        s = @(x) (x>=0) .* 0.9 + 0.7 .* (x<0);
    end
%     eps_sig = 0.02;
%     if edited
%         s = @(x) 0.65 + (0.8 - 0.65) ./ (1 + exp(-x ./ eps_sig));
%     else
%         s = @(x) 0.35 + (0.8 - 0.35) ./ (1 + exp(-x ./ eps_sig));
%     end
elseif testcase == 2
    if edited
        s_low = 0.75; s_bar = 0.85;
    else
        s_low = 0.8; s_bar = 0.85;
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
        y_start = 0.6705; y_end = 0.8297; Amp = 0.05; n_z = 4;
    else
        y_start = 0.44075;  y_end = 0.7594; Amp = 0.15;  n_z = 4;
    end
    ems = (y_end - y_start)/(2*R_int);
    s = @(x) (x <= -R_int) .* y_start  ...
       + (x > -R_int & x < R_int) .* ( y_start + (y_end - y_start)/(2*R_int) .* (x+R_int) ...
                                 + Amp .* sin(n_z*pi*(x+R_int)/R_int) ) ...
       + (x >= R_int) .* y_end;

elseif testcase == 4 && is_s_const
    if edited
        s =  0.85 ;
    else
        s = 0.95 ;
    end

elseif testcase == 5 && is_s_const
    s = 0.75;
end


if edited
    filename = sprintf('Data/fine_file_level=%d_case%d_kappa=%.1f_edited1.mat',max_power,testcase,kappa);
else
    filename = sprintf('Data/fine_file_level=%d_case%d_kappa=%.1f.mat',max_power,testcase,kappa);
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

%% Step 1: fine (reference) solution
if fileExist
    load(filename);
else
    starttime = tic;
    fprintf('Assembling overkill (reference) system at power = %d ...\n', max_power);
    [x_fine, A_fine, ~, M_fine] = assemble_for_power_streamed(max_power, R_int, R_ext, ...
         N_out_scale, s, kappa,f,...
         Q_ident, Q_adj, Q_far, is_s_const);

    x_fine = [x_fine(1)-2^(-max_power), x_fine, x_fine(end)+ 2^(-max_power)];
    fprintf('Assembling took %.2f ...\n', toc(starttime));
    %%
    L_fine = chol(M_fine, 'lower');
    

    n_fine = length(x_fine)-2;
    fprintf('Fine interior nodes: %d\n', n_fine);

    Z_fine_all = randn(n_fine, n_samples);


    % precompute all RHS as columns of B
    B_fine = L_fine * Z_fine_all;   % size n x n_samples

    tic;
    % block solve — keep A_fine in double if requested (more stable)
    
    %U_fine_samples = A_fine \ B_fine; %very bad when s > 0.5 beacuse
                                       %condest(A_fine) is very large
    tol = 1.0e-11;
    % Use incomplete Cholesky preconditioner
    L_inc = chol(A_fine, 'lower');
    %[L_inc, U_inc] = ilu(A_fine);
    U_fine_samples = zeros(n_fine, n_samples);
    U_fine_samples_all = zeros(n_fine+2, n_samples);
    %this solver performs a bit better than A_fine\B_fine. It uses
    %preconditioning. If you don't like replace with: U_fine_samples = A_fine\B_fine
    maxit = n_fine;
    parfor k = 1:n_samples
        [U_fine_samples(:,k), flag, relres] = gmres(A_fine, B_fine(:,k), [], tol, maxit, L_inc, L_inc');
        if flag ~= 0
            warning('GMRES did not converge for sample %d', k);
        end
    end
    U_fine_samples_all(2:end-1,:) = U_fine_samples;
    t_solve = toc; % could time if desired
    fprintf('Block solve done in %.3f s\n', t_solve);
    % save fine solution to workspace and file
    x_interior_fine = x_fine(:);
    if save_fine_matrices
        save(filename,'U_fine_samples', 'B_fine', 'Z_fine_all', 'n_fine', 'L_fine', 'x_interior_fine','A_fine','M_fine','max_power', 's', 'kappa','-v7.3');
    end
    fprintf('Saved fine samples to file.\n');
end



%% Step 2: coarse levels (assemble + solve) — do not store per-sample coarse solutions
% -------------------------
n_levels = length(powers_to_run);                % number of coarse levels
x_coarse_list = cell(n_levels,1);
stiff_coarse_list = cell(n_levels,1);
mass_coarse_list = cell(n_levels,1);
interp_matr_list = cell(n_levels,1);
R_int_mat_list = cell(n_levels,1);
hvals = zeros(n_levels,1);

%
for ip = 1:n_levels
    power = powers_to_run(ip);
    fprintf('Assembling coarse system at power = %d ...\n', power);
    t2 = tic;
    [x_coarse, A_coarse, ~,  M_coarse] = assemble_for_power_streamed( ...
    power, R_int, R_ext, ...
    N_out_scale, ...
    s, kappa,f, Q_ident, Q_adj, Q_far, is_s_const);

    fprintf('Assembling coarse system at power = %d took %.3f...\n', power, toc(t2));
    
    x_coarse = [x_coarse(1)-2^(-power), x_coarse, x_coarse(end)+2^(-power)];
    
    x_coarse_list{ip} = x_coarse;
    stiff_coarse_list{ip} = A_coarse;
    mass_coarse_list{ip} = M_coarse;

    interp_matr_list{ip} = interp_matrix(x_interior_fine(2:end-1), x_coarse(2:end-1));
    R_int_mat_list{ip} = M_coarse \ (interp_matr_list{ip}' * M_fine);   % (n_coarse x n_fine)
    hvals(ip) = x_coarse(2) - x_coarse(1);
end
x_coarse_list{end+1} = x_fine;
%%
% ----------------------------
% --- BEFORE the levels loop ---
% ----------------------------
% ---- existing L2 precomputed variables (kept as you had) ----
Mf_Uf = M_fine * U_fine_samples;
Uf_energy = sum(U_fine_samples .* Mf_Uf, 1);  % 1 x n_samples (mass-weighted L2 as before)


U_coarse_mean = cell(n_levels,1);
U_l = cell(n_levels+1,1); %U_coarse_samples_all and U_fine_samples
% ---------------------------------------------------------------------------
% original containers (unchanged)
sqerr_samples = zeros(n_levels, n_samples);
if powers_to_run(end) == max_power-1
    E_sq = nan(n_levels, n_samples);
else
    E_sq = nan(n_levels-1, n_samples);
end
U_c_f_prev = [];
% ---------------------------------------------------------------------------
B_1 = cell(3,1);
B_1{3} = B_fine(:,1);
for j = 1:n_levels
    A_j = stiff_coarse_list{j};
    I_j = interp_matr_list{j};
    R_j = R_int_mat_list{j};   % M-orthogonal fine → coarse

    % coarse RHS (same as before)
    B_coarse = I_j' * B_fine;
    if j== n_levels-1 || j == n_levels
        B_1{j-(n_levels-2)} = B_coarse(:,1);
    end

    U_coarse_samples_all = A_j \ B_coarse;   % n_coarse x n_samples
    size_t = size(U_coarse_samples_all, 2);
    U_coarse_samples = [ ...
    zeros(1, size_t); 
    U_coarse_samples_all; 
    zeros(1, size_t) ];
    U_l{j} = U_coarse_samples;

    P_jp1_j = interp_matrix(x_coarse_list{j+1}(2:end-1), x_coarse_list{j}(2:end-1));
    U_f_c = P_jp1_j * U_coarse_samples_all;
    if j > 1
        % paired difference (same sample index): (fine-level) - (previous fine-level)
        D = U_coarse_samples_all - U_c_f_prev;  

        % L2 pairing (mass-weighted) - unchanged
        MD = mass_coarse_list{j} * D;
        E_sq(j-1, :) = sum(D .* MD, 1);
    end

    U_c_f_prev = U_f_c;

    if powers_to_run(j) == max_power-1
        D = U_fine_samples - U_c_f_prev;  
        % L2 pairing (mass-weighted) - unchanged
        MD = M_fine * D;
        E_sq(j, :) = sum(D .* MD, 1);  
    end
    % -------------------------------------------------------------
    % compute inner-product terms vectorized without storing per-sample solutions
    % -------------------------------------------------------------
    % L2-version (mass-weighted) - unchanged algebraic expansion
    IMI_j = I_j' * M_fine * I_j;
    IMU_j = I_j' * Mf_Uf;
    term2 = sum(U_coarse_samples_all .* IMU_j, 1);
    term3 = sum(U_coarse_samples_all .* (IMI_j * U_coarse_samples_all), 1);
    sqerr_samples(j,:) = Uf_energy - 2*term2 + term3;


    fprintf('Level %d done: mean nnz(A) = %d, mean nnz(M) = %d\n', powers_to_run(j), nnz(A_j), nnz(mass_coarse_list{j}));
end
U_l{end} = U_fine_samples_all;
for j = 1:n_levels
    U_coarse_mean{j} = mean(U_l{j}, 2);
end
% --------------------
% compute errors (as before) - L2 (mass-weighted)
% --------------------
L2_errors_M = sqrt(mean(sqerr_samples, 2));


% -------------------------
% RMS of paired differences -> used for EOC (unchanged logic for L2)
% -------------------------
rmsE = zeros(length(E_sq(:,1)),1);
for r = 1:length(E_sq(:,1))
    rmsE(r) = sqrt(mean(E_sq(r, :)));
end


% use corresponding h values: h_with_fine has length total_rows already in your code
if length(E_sq(:,1)) == n_levels
    h_with_fine = [hvals; 2^(-max_power)];
else
    h_with_fine = hvals;
end

% -------------------------
% compute discrete slope p_k for L2 (mass-weighted) (unchanged)
% -------------------------
x_1 = log(h_with_fine(2:end));
y_1 = log(rmsE);
rates_L2_M = - (y_1(2:end)-y_1(1:end-1))./log(2);
fprintf('Test case = %d\n', testcase)


L2_error = zeros(max_power - powers_to_run(1), 1);
h_vals   = zeros(max_power - powers_to_run(1), 1);

qorder = 50;   % Gauss order

for power = powers_to_run(1):max_power

    i = power - powers_to_run(1) + 1;

    x = x_coarse_list{i}(:);   % nodes on current level
    n = length(x);

    % Project fine solution to current grid
    if power < max_power
        P_f_power = interp_matrix(x_coarse_list{i+1}, x_coarse_list{i});
        U_f_c = P_f_power * U_l{i};
    else
        U_f_c = U_l{i};
    end

    if i > 1
        h_vals(i-1) = 2^(-power);

        err2_elem = zeros(n-1, 1);

        % Loop over elements
        parfor e = 1:(n-1)

            x0 = x(e);
            x1 = x(e+1);
            h  = x1 - x0;

            % Gauss quadrature on [x0, x1]
            [q, w] = lgwt(qorder, x0, x1);

            % Linear basis functions
            t   = (q - x0) / h;
            Phi = [1 - t, t];    % nq × 2

            % FEM solutions at quadrature points (nq × Ns)
            ul   = Phi * U_l{i}([e, e+1], :);
            ulm1 = Phi * U_f_c_prev([e, e+1], :);

            % Element contribution:
            %   integrate in space, then average over samples
            err2_elem(e) = mean( sum( w .* (ul - ulm1).^2, 1 ) );
        end

        % L2 error for this level
        L2_error(i-1) = sqrt( sum(err2_elem) );
    end

    % Store projected solution for next level
    U_f_c_prev = U_f_c;

end

%%
rates_L2 = diff(log(L2_error))./diff(log(h_vals));

if is_s_const
    under_s=s;
    under_s_ms_rate= 2*under_s-0.5;
else
    under_s = min(s(-R_ext:2^(-max_power):R_ext));
    under_s_ms_rate= 2*under_s-0.5;
end

powers = [powers_to_run, max_power];
fprintf('Levels   L_2_M     L_2     2s-0.5 \n')
for i = 1 : length(rates_L2)
    fprintf('%d,%d,%2d   %.4f   %.4f    %.3f\n',...
        powers(i),powers(i+1), powers(i+2), rates_L2_M(i), rates_L2(i), under_s_ms_rate)
end


if ~is_s_const
    mean_s = integral(s, -R_int, R_int)/(2*R_int);
    fprintf('2*Mean(s) - 0.5 = %.4f\n', 2*mean_s-0.5)
else
    mean_s = s;
end

% -------------------------
% Step 3: plot convergence (using self-convergence errors rmsE)
% -------------------------
%% plot

% --- self-convergence data ---
% rmsE has one entry per consecutive pair; h_with_fine(2:end) are the
% finer-level h values in each pair.
hvals_plot = h_with_fine(2:end);
hvals_plot = hvals_plot(:);
errors1    = rmsE(:);

x = log(hvals_plot);
y = log(errors1);

% linear fit in log-log (kept for filename and diagnostics only)
pfit = polyfit(x, y, 1);
alpha = pfit(1);
logC  = pfit(2);

% estimate slope std error (simple linear regression)
yfit = polyval(pfit, x);
resid = y - yfit;
n = numel(x);
s_yx = sqrt( sum(resid.^2) / max(n - 2, 1) ); % guard against n<=2
Sxx = sum((x - mean(x)).^2);
slope_se = s_yx / sqrt(max(Sxx, eps));
% approximate 95% CI (tcrit fallback ~2 if Statistics Toolbox missing)
try
    tcrit = tinv(0.975, n-2);
catch
    tcrit = 2;
end
slope_CI = alpha + tcrit * [-1, 1] * slope_se;

% --- prepare figure display settings ---
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
set(0,'defaultfigurecolor',[1 1 1]);

figure('Units', 'pixels', 'Position', [500 100 600 500]);
loglog(hvals_plot, errors1, 'o-', 'LineWidth', 3, 'MarkerSize', 8); hold on;
grid on; box on;

% --- theoretical rate line (dashed) ---

% choose multiplicative constant so the theoretical line passes through the midpoint
mid = round(numel(hvals_plot)/2);
C_th = errors1(mid) / (hvals_plot(mid)^under_s_ms_rate);

% shift_dex: shift in decades (log10). Positive -> line moves upward (does NOT coincide).
if edited
    shift_dex = 0.1;            % try 0.05 (≈12% up); tune between ~0.02 and 0.2 as needed
else
    shift_dex = 0.01;
end
shift_factor = 10^shift_dex; % multiplicative factor in linear space

C_th = C_th * shift_factor;

hplot = logspace(log10(min(hvals_plot)), log10(max(hvals_plot)), 200);
theo_line = C_th .* (hplot .^ under_s_ms_rate);

hold on;
h_theo = loglog(hplot, theo_line, '--', 'LineWidth', 3);
% optional: change theoretical line color so it's visually distinct
set(h_theo, 'Color', [0.2 0.2 0.2]);

% ================== ADDED: mean(s)-based theoretical line ==================
mean_ms_rate = 2*mean_s - 0.5;

% scale through first data point


% --- force this line BELOW the error curve ---
if edited
    C_mean = errors1(mid) / (hvals_plot(mid)^mean_ms_rate);
    down_shift_dex = 0.1;          % 0.3 decades ≈ factor 2 downward
else
    C_mean = errors1(mid) / (hvals_plot(mid)^mean_ms_rate);
    down_shift_dex = 0.00001;
end
C_mean = C_mean * 10^(-down_shift_dex);

mean_line = C_mean .* (hplot .^ mean_ms_rate);
if ~is_s_const
    h_mean = loglog(hplot, mean_line, '--', 'LineWidth', 3);
    set(h_mean, 'Color', [1 0 0]);   % red dashed
end
% ===========================================================================


ax = gca;                 
ax.FontSize = 22;
xmin = min(hplot);
xmax = max(hplot);
% force the x axis to exactly match the domain (no extra margin)
ax.XLim = [xmin-0.0001, xmax+0.0001];

% define base-2 ticks over your h-range
kmin = floor(log2(min(hvals_plot)));
kmax = ceil(log2(max(hvals_plot)));
xticks = 2.^(kmin:kmax);

ax.XTick = xticks;
ax.XTickLabel = arrayfun(@(k) sprintf('$2^{%d}$', k), kmin:kmax, ...
                         'UniformOutput', false);

ax.TickLabelInterpreter = 'latex';

% labels & title
xlabel('$h$', 'Interpreter', 'latex', 'FontSize', 26);
ylabel('$\|u_l - u_{l-1}\|_{L_2}$', 'Interpreter', 'latex', 'FontSize', 26);

if testcase == 1
    title(sprintf('FEM Converg.: $s$ step function, $\\underline{s}=%.2f, \\kappa = %.1f$', under_s, kappa), 'Interpreter', 'latex', 'FontSize', 25);
elseif testcase == 2
    title(sprintf('FEM Converg.: $s$ Gaussian bump, $\\underline{s}=%.2f, \\kappa = %.1f$', under_s, kappa), 'Interpreter', 'latex', 'FontSize', 25);
elseif testcase == 3
    title(sprintf('FEM Converg.: $s$ oscillatory ramp, $\\underline{s}=%.2f, \\kappa = %.1f$', under_s, kappa), 'Interpreter', 'latex', 'FontSize', 25);
elseif testcase == 4 || testcase == 5
    title(sprintf('FEM Converg.: $s$ constant, $s=%.2f, \\kappa = %.1f$',under_s, kappa), 'Interpreter', 'latex', 'FontSize', 25);
end
% legend: show computed error and theoretical rate labelled as "best_ms_rate"
if ~is_s_const
    legend_labels = { sprintf('Computed rate = %.3f',alpha), ...
    sprintf('$2\\underline{s}-0.5 = %.2f$', under_s_ms_rate), ...
    sprintf('$2Mean(s)-0.5 = %.3f$', mean_ms_rate)};
else
    legend_labels = { sprintf('Computed rate = %.3f',alpha), ...
    sprintf('$2\\underline{s}-0.5 = %.3f$', under_s_ms_rate)};
end
lg = legend(legend_labels, 'Interpreter', 'latex', 'Location', 'SouthEast', 'FontSize', 24);
%lg.Position(4) = lg.Position(4) * 0.8;  % shrink height by 10% (tweak as needed)

% diagnostics to command window
fprintf('Fitted slope (alpha) = %.6g, slope_se = %.6g, 95%% CI = [%.6g, %.6g]\n', alpha, slope_se, slope_CI(1), slope_CI(2));
fprintf('Plotted theoretical slope best_ms_rate = %.6g (line scaled through first data point).\n', under_s_ms_rate);

if edited
    fname = sprintf('Figures/FEM_V1_conv_case%d_ms_rate=%.3f_edited_msfit=%.3f_kappa=%.2f_min_s=%.3f.pdf', testcase, under_s_ms_rate, alpha, kappa, under_s);
else
    fname = sprintf('Figures/FEM_V1_conv_case%d_ms_rate=%.3f_msfit=%.3f_kappa=%.2f_min_s=%.3f.pdf', testcase, under_s_ms_rate, alpha,kappa, under_s);
end
export_fig(fname, '-pdf', '-painters')


%%
% --- prepare figure display settings ---
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
set(0,'defaultfigurecolor',[1 1 1]);
figure('Units','normalized','Position',[0.05 0.45 0.6 0.35])

plot(x_coarse_list{end-2}(1:10), B_1{1}(1:10), 'k-s', 'LineWidth', 1.5)
grid on
% ---------- Level L-2 ----------
hold on
plot(x_coarse_list{end-1}(2:20), B_1{2}(2:20), 'b-+', 'LineWidth', 1.5)
hold on
% ---------- Level L-3 ----------
plot(x_coarse_list{end}(4:40), B_1{3}(4:40), 'r-*', 'LineWidth', 1.5)

legend_labels = {'Level L-2','Level L-1','Level L'};
legend(legend_labels, 'Interpreter', 'latex', 'Location', 'NorthWest', 'FontSize', 24);    
title('RHS: $B_L$, $B_{L-1}=P_{L,L-1}^T B_L$ and $B_{L-2}=P_{L,L-2}^T B_L$','Interpreter','latex','FontSize',24)
xlabel('$x$','Interpreter','latex', 'FontSize', 24)
ylabel('$B_l(x)$','Interpreter','latex', 'FontSize', 24)
export_fig('Figures/rhs_three_consecutive_levels.pdf', '-pdf', '-painters')

%%

U_fine_mean = mean(U_fine_samples_all,2);
figure('Units', 'pixels', 'Position', [100 100 800 400]);
plot(x_interior_fine,U_fine_mean, 'LineWidth', 1.5)
hold on
max_uf = max(U_fine_mean);
min_uf = min(U_fine_mean);
% initialize legend labels
legend_labels = {sprintf('U ref. - $h^{-%d}$)', max_power)};
for i = 1:length(powers_to_run)
    power = powers_to_run(i);    
    plot(x_coarse_list{i}(:), U_coarse_mean{i}(:), 'LineWidth', 1.5);
    
    % add label for this coarse power
    legend_labels{end+1} = sprintf('U coarse - $h^{-%d}$', power);
end
ax = gca;                 
ax.FontSize = 14;
if min_uf > 0
    ylim([0.3*min_uf,2* max_uf])
else
    ylim([1.7*min_uf,2* max_uf])
end
nItems = numel(legend_labels);
nCols = min(nItems, 4);         % max columns (tweak as needed)
lg = legend(legend_labels, ...
    'Location','north', ...
    'Orientation','horizontal', ...
    'NumColumns', nCols, ...
    'FontSize', 18, ...        % smaller legend font
    'Interpreter','latex', ...
    'Box','on');               % or 'off' if you prefer no box

% reduce the legend padding (MATLAB R2021a+: use lg.ItemTokenSize / lg.Interpreter tweaks)
% Slightly shrink the legend box to save vertical space:
lg.Position(4) = lg.Position(4) * 0.7;  % shrink height by 10% (tweak as needed)
grid on; box on;
title('FEM convergence: Fine vs. coarse means', 'Interpreter', 'latex', 'FontSize', 26)
xlabel('$x$','FontSize', 22); ylabel('Mean $u$','FontSize', 22); 
if edited
    export_fig(sprintf('Figures/FEM_conv_means_case%d_edited_kappa=%.2f_min_s=%.3f.pdf', testcase, kappa, under_s), '-pdf', '-painters')
else
    export_fig(sprintf('Figures/FEM_conv_means_case%d.pdf_kappa=%.2f_min_s=%.3f', testcase,kappa, under_s), '-pdf', '-painters')
end

fprintf('========================================================\n')

%% ====================================================================
%  COVARIANCE KERNEL ERROR: ||R_l - R_{l-1}||_{L_2(G x G)}
%  ------------------------------------------------------------------
%  Self-convergence AND reference-based errors.
%
%  Covariance matrix:  C = A^{-1} M A^{-T}   (A^{-T} = (A^{-1})^T)
%  L2(GxG) norm:  ||R||_{L2}^2 = tr(M C M C^T) = ||L^T C L||_F^2
%                 where L = chol(M,'lower').
%
%  Self-convergence: ||R_l - R_{l-1}||  between consecutive pairs.
%  Reference-based:  ||R_fine - R_h||   each level vs overkill fine.
%
%  Theory (BSX, spectral operators): h^{min(4s - d/2, p+1)}.
% ====================================================================
fprintf('\n========================================================\n');
fprintf(' COVARIANCE KERNEL ERROR  (deterministic, no MC noise)\n');
fprintf('========================================================\n');

% --- compute covariance matrix on every level (including fine) ---
n_all = n_levels + 1;            % coarse levels + fine level
C_all = cell(n_all, 1);         % exact covariance on each grid
M_all = cell(n_all, 1);         % mass matrix on each grid
x_all = cell(n_all, 1);         % nodes on each grid

for jj = 1:n_levels
    fprintf('Computing covariance on level %d (power=%d) ...', jj, powers_to_run(jj));
    t_lev = tic;
    A_h = stiff_coarse_list{jj};
    M_h = mass_coarse_list{jj};
    n_c = size(A_h, 1);
    G_h = full(A_h) \ eye(n_c);          % A_h^{-1}
    C_all{jj} = G_h * full(M_h) * G_h';  % A^{-1} M A^{-T}
    M_all{jj} = M_h;
    x_all{jj} = x_coarse_list{jj};
    fprintf(' %.1f s\n', toc(t_lev));
end
% fine level
fprintf('Computing covariance on fine level (power=%d) ...', max_power);
t_lev = tic;
G_fine_dense = full(A_fine) \ eye(n_fine);
C_all{n_all} = G_fine_dense * full(M_fine) * G_fine_dense';
M_all{n_all} = M_fine;
x_all{n_all} = x_interior_fine;
fprintf(' %.1f s\n', toc(t_lev));

% =========================================================================
% (A) Self-convergence: consecutive-level differences
% =========================================================================
n_pairs = n_all - 1;
cov_self_err = zeros(n_pairs, 1);
cov_self_h   = zeros(n_pairs, 1);

for jj = 1:n_pairs
    fprintf('Cov self-conv: level %d vs %d ...', jj, jj+1);
    t_lev = tic;

    % finer grid = level jj+1
    M_fine_loc = M_all{jj+1};
    C_fine_loc = C_all{jj+1};

    % coarser grid = level jj
    x_coarse_loc = x_all{jj};
    C_coarse_loc = C_all{jj};

    % interpolation: coarse -> fine
    P_loc = interp_matrix(x_all{jj+1}(2:end-1), x_coarse_loc(2:end-1));
    C_coarse_on_fine = P_loc * C_coarse_loc * P_loc';

    % L2(G x G) norm via mass-weighted Frobenius
    L_loc  = chol(M_fine_loc, 'lower');
    DeltaC = C_fine_loc - C_coarse_on_fine;
    W      = L_loc' * DeltaC * L_loc;
    cov_self_err(jj) = norm(W, 'fro');

    % h for the finer level in this pair
    if jj < n_all - 1
        cov_self_h(jj) = hvals(jj+1);
    else
        cov_self_h(jj) = 2^(-max_power);
    end
    fprintf(' %.1f s   err = %.4e\n', toc(t_lev), cov_self_err(jj));
end

cov_self_rates = -diff(log(cov_self_err)) ./ log(2);

% =========================================================================
% (B) Reference-based: each coarse level vs overkill fine
% =========================================================================
C_fine_ref = C_all{n_all};
L_fine_ref = chol(M_all{n_all}, 'lower');

cov_ref_err  = zeros(n_levels, 1);
cov_ref_h    = hvals;

for jj = 1:n_levels
    fprintf('Cov ref-based: level %d (power=%d) vs fine ...', jj, powers_to_run(jj));
    t_lev = tic;

    I_j = interp_matr_list{jj};     % n_fine x n_coarse  (precomputed)
    C_h_on_fine = I_j * C_all{jj} * I_j';

    DeltaC = C_fine_ref - C_h_on_fine;
    W      = L_fine_ref' * DeltaC * L_fine_ref;
    cov_ref_err(jj) = norm(W, 'fro');

    fprintf(' %.1f s   err = %.4e\n', toc(t_lev), cov_ref_err(jj));
end

cov_ref_rates = -diff(log(cov_ref_err)) ./ log(2);

% =========================================================================
% (C) Interior-only errors for MULTIPLE R_half values
%     Sweeps R_half/R_int = 0.5, 0.6, 0.7, 0.8, 0.9, and min(0.95, 1-h_l/R_int)
%     Measures ||R - R_h||_{L2(D_int x D_int)} away from boundary
% =========================================================================

% Build the list of R_half fractions
R_half_fracs_fixed = [0.5, 0.6, 0.7, 0.8, 0.9];
R_half_list_fixed  = R_half_fracs_fixed * R_int;

% For each level, compute the adaptive R_half = min(0.95*R_int, R_int - h_l)
% We'll use the coarsest level's h for the "adaptive" fraction so the same
% interior domain is used across all levels (needed for rate computation).
% Actually, each level has a different h_l, so the adaptive R_half varies per level.
% We handle this by computing the adaptive fraction per level in the loop below.

% Storage: rows = R_half index, cols = levels
% We'll have n_Rhalf = length(fixed) + 1 (the adaptive one)
n_Rhalf_fixed = length(R_half_fracs_fixed);

% Pre-allocate storage for all R_half tests
% For reference-based: n_Rhalf_fixed rows, n_levels cols
all_ref_int_err   = zeros(n_Rhalf_fixed, n_levels);
all_ref_int_rates = zeros(n_Rhalf_fixed, n_levels-1);
all_self_int_err  = zeros(n_Rhalf_fixed, n_pairs);
all_self_int_rates= zeros(n_Rhalf_fixed, max(n_pairs-1,1));
all_fit_self_int  = zeros(n_Rhalf_fixed, 1);
all_fit_ref_int   = zeros(n_Rhalf_fixed, 1);
all_us_int        = zeros(n_Rhalf_fixed, 1);

fprintf('\n=========================================================================\n');
fprintf('  INTERIOR DOMAIN SWEEP: R_half/R_int = ');
fprintf('%.2f  ', R_half_fracs_fixed); fprintf('\n');
fprintf('=========================================================================\n');

for rr = 1:n_Rhalf_fixed
    R_half = R_half_list_fixed(rr);
    fprintf('\n--- Interior errors on [%.2f, %.2f]  (R_half/R_int = %.2f, delta = %.2f) ---\n', ...
        -R_half, R_half, R_half/R_int, R_int - R_half);

    % Self-convergence (interior)
    for jj = 1:n_pairs
        x_fine_loc  = x_all{jj+1};
        idx_int     = find(abs(x_fine_loc) <= R_half);
        M_fine_loc  = M_all{jj+1};
        C_fine_loc  = C_all{jj+1};
        P_loc       = interp_matrix(x_fine_loc(2:end-1), x_all{jj}(2:end-1));
        C_coarse_on_fine = P_loc * C_all{jj} * P_loc';
        DeltaC      = C_fine_loc - C_coarse_on_fine;
        M_int_loc   = M_fine_loc(idx_int, idx_int);
        DC_int      = DeltaC(idx_int, idx_int);
        L_int_loc   = chol(M_int_loc, 'lower');
        W_int       = L_int_loc' * DC_int * L_int_loc;
        all_self_int_err(rr, jj) = norm(W_int, 'fro');
    end
    if n_pairs > 1
        all_self_int_rates(rr, :) = -diff(log(all_self_int_err(rr,:))) ./ log(2);
    end

    % Reference-based (interior)
    x_fine_nodes = x_all{n_all};
    idx_int_fine = find(abs(x_fine_nodes) <= R_half);
    M_fine_int   = M_all{n_all}(idx_int_fine, idx_int_fine);
    L_fine_int   = chol(M_fine_int, 'lower');
    C_fine_int   = C_fine_ref(idx_int_fine, idx_int_fine);

    for jj = 1:n_levels
        I_j = interp_matr_list{jj};
        C_h_on_fine = I_j * C_all{jj} * I_j';
        DC_int      = C_fine_int - C_h_on_fine(idx_int_fine, idx_int_fine);
        W_int       = L_fine_int' * DC_int * L_fine_int;
        all_ref_int_err(rr, jj) = norm(W_int, 'fro');
    end
    all_ref_int_rates(rr, :) = -diff(log(all_ref_int_err(rr,:))) ./ log(2);

    % Fitted slope (ensure both args are row vectors for polyfit)
    all_fit_self_int(rr) = polyfit(log(cov_self_h(:)'), log(all_self_int_err(rr,:)), 1) * [1;0];
    all_fit_ref_int(rr)  = polyfit(log(cov_ref_h(:)'),  log(all_ref_int_err(rr,:)),  1) * [1;0];

    % Local s_min on this interior domain
    if is_s_const
        all_us_int(rr) = s;
    else
        all_us_int(rr) = min(s(-R_half:2^(-max_power):R_half));
    end
end

% --- Adaptive R_half per level: min(0.95*R_int, R_int - h_l) ---
fprintf('\n--- Adaptive R_half = min(0.95*R_int, R_int - h_l) per level ---\n');
adaptive_ref_int_err = zeros(1, n_levels);
adaptive_self_int_err = zeros(1, n_pairs);
adaptive_R_half = zeros(1, n_levels);
for jj = 1:n_levels
    h_l = 2^(-powers_to_run(jj));
    R_half_adapt = min(0.95*R_int, R_int - h_l);
    adaptive_R_half(jj) = R_half_adapt;

    % Reference-based
    x_fine_nodes = x_all{n_all};
    idx_int_fine = find(abs(x_fine_nodes) <= R_half_adapt);
    M_fine_int   = M_all{n_all}(idx_int_fine, idx_int_fine);
    L_fine_int   = chol(M_fine_int, 'lower');
    C_fine_int_a = C_fine_ref(idx_int_fine, idx_int_fine);

    I_j = interp_matr_list{jj};
    C_h_on_fine = I_j * C_all{jj} * I_j';
    DC_int      = C_fine_int_a - C_h_on_fine(idx_int_fine, idx_int_fine);
    W_int       = L_fine_int' * DC_int * L_fine_int;
    adaptive_ref_int_err(jj) = norm(W_int, 'fro');
    fprintf('  Level %d: h=%.4e, R_half=%.4f, delta=%.4f, ref err=%.4e\n', ...
        jj, h_l, R_half_adapt, R_int - R_half_adapt, adaptive_ref_int_err(jj));
end
adaptive_ref_int_rates = -diff(log(adaptive_ref_int_err)) ./ log(2);
for jj = 1:n_pairs
    if jj < n_pairs
        h_l = 2^(-powers_to_run(jj+1));  % use the finer level's h for the pair
    else
        h_l = 2^(-max_power);             % last pair: fine = overkill level
    end
    R_half_adapt = min(0.95*R_int, R_int - h_l);

    x_fine_loc  = x_all{jj+1};
    idx_int     = find(abs(x_fine_loc) <= R_half_adapt);
    M_fine_loc  = M_all{jj+1};
    C_fine_loc  = C_all{jj+1};
    P_loc       = interp_matrix(x_fine_loc(2:end-1), x_all{jj}(2:end-1));
    C_coarse_on_fine = P_loc * C_all{jj} * P_loc';
    DeltaC      = C_fine_loc - C_coarse_on_fine;
    M_int_loc   = M_fine_loc(idx_int, idx_int);
    DC_int      = DeltaC(idx_int, idx_int);
    L_int_loc   = chol(M_int_loc, 'lower');
    W_int       = L_int_loc' * DC_int * L_int_loc;
    adaptive_self_int_err(jj) = norm(W_int, 'fro');
end
adaptive_self_int_rates = -diff(log(adaptive_self_int_err)) ./ log(2);

% =========================================================================
% Theoretical rate and diagnostics
% =========================================================================
if is_s_const
    us_cov = s;
else
    us_cov = min(s(-R_ext:2^(-max_power):R_ext));
end
cov_theory_rate = min([4*us_cov - d/2, us_cov+1/2, 2]);   % p+1 = 2 barrier for linear elements

% --- combined table (full domain) ---
fprintf('\n  === FULL DOMAIN covariance table (d=%d, s_min=%.3f, kappa=%.1f) ===\n', d, us_cov, kappa);
fprintf('  Theoretical rate (BSX):  min(4s-d/2, s+1/2, p+1) = %.3f\n\n', cov_theory_rate);
fprintf('  %-12s  %-12s  %-16s  %-8s  %-16s  %-8s\n', ...
    'Pair/Level', 'h', 'Self-conv err', 'Rate', 'Ref-based err', 'Rate');
fprintf('  %s\n', repmat('-', 1, 82));
for jj = 1:n_levels
    if jj <= n_pairs
        sc_err_str = sprintf('%.6e', cov_self_err(jj));
        if jj > 1, sc_rate_str = sprintf('%.3f', cov_self_rates(jj-1));
        else,       sc_rate_str = '---'; end
        if jj < n_pairs, pair_str = sprintf('%d,%d', powers_to_run(jj), powers_to_run(jj+1));
        else,             pair_str = sprintf('%d,%d', powers_to_run(jj), max_power); end
    else
        sc_err_str = '---'; sc_rate_str = '---'; pair_str = '---';
    end
    rb_err_str = sprintf('%.6e', cov_ref_err(jj));
    if jj > 1, rb_rate_str = sprintf('%.3f', cov_ref_rates(jj-1));
    else,       rb_rate_str = '---'; end
    fprintf('  %-12s  %.4e  %-16s  %-8s  %-16s  %-8s\n', ...
        pair_str, cov_ref_h(jj), sc_err_str, sc_rate_str, rb_err_str, rb_rate_str);
end

% --- combined table for each fixed R_half ---
for rr = 1:n_Rhalf_fixed
    R_half = R_half_list_fixed(rr);
    cov_theory_rate_int = min(4*all_us_int(rr) - d/2, 2);
    fprintf('\n  === INTERIOR [%.2f, %.2f] covariance table  (delta=%.2f, s_min=%.4f, theory_int=%.3f) ===\n', ...
        -R_half, R_half, R_int-R_half, all_us_int(rr), cov_theory_rate_int);
    fprintf('  %-12s  %-12s  %-16s  %-8s  %-16s  %-8s\n', ...
        'Pair/Level', 'h', 'Self-conv err', 'Rate', 'Ref-based err', 'Rate');
    fprintf('  %s\n', repmat('-', 1, 82));
    for jj = 1:n_levels
        if jj <= n_pairs
            sc_err_str = sprintf('%.6e', all_self_int_err(rr,jj));
            if jj > 1, sc_rate_str = sprintf('%.3f', all_self_int_rates(rr,jj-1));
            else,       sc_rate_str = '---'; end
            if jj < n_pairs, pair_str = sprintf('%d,%d', powers_to_run(jj), powers_to_run(jj+1));
            else,             pair_str = sprintf('%d,%d', powers_to_run(jj), max_power); end
        else
            sc_err_str = '---'; sc_rate_str = '---'; pair_str = '---';
        end
        rb_err_str = sprintf('%.6e', all_ref_int_err(rr,jj));
        if jj > 1, rb_rate_str = sprintf('%.3f', all_ref_int_rates(rr,jj-1));
        else,       rb_rate_str = '---'; end
        fprintf('  %-12s  %.4e  %-16s  %-8s  %-16s  %-8s\n', ...
            pair_str, cov_ref_h(jj), sc_err_str, sc_rate_str, rb_err_str, rb_rate_str);
    end
end

% --- Adaptive R_half table ---
fprintf('\n  === ADAPTIVE R_half = min(0.95*R_int, R_int - h_l) ===\n');
fprintf('  %-12s  %-12s  %-12s  %-12s  %-16s  %-8s\n', ...
    'Level', 'h', 'R_half', 'delta', 'Ref-based err', 'Rate');
fprintf('  %s\n', repmat('-', 1, 82));
for jj = 1:n_levels
    rb_err_str = sprintf('%.6e', adaptive_ref_int_err(jj));
    if jj > 1, rb_rate_str = sprintf('%.3f', adaptive_ref_int_rates(jj-1));
    else,       rb_rate_str = '---'; end
    fprintf('  %-12d  %.4e  %.4f       %.4f       %-16s  %-8s\n', ...
        powers_to_run(jj), 2^(-powers_to_run(jj)), adaptive_R_half(jj), ...
        R_int - adaptive_R_half(jj), rb_err_str, rb_rate_str);
end

% --- Summary table: fitted slopes for all R_half values ---
fprintf('\n  === SUMMARY: Fitted slopes vs R_half/R_int ===\n');
fprintf('  %-12s  %-12s  %-14s  %-14s  %-14s  %-14s\n', ...
    'R_half/R_int', 'delta', 's_min(int)', 'theory_int', 'fit_self', 'fit_ref');
fprintf('  %s\n', repmat('-', 1, 90));
for rr = 1:n_Rhalf_fixed
    R_half = R_half_list_fixed(rr);
    cov_theory_rate_int = min(4*all_us_int(rr) - d/2, 2);
    fprintf('  %-12.2f  %-12.2f  %-14.4f  %-14.4f  %-14.4f  %-14.4f\n', ...
        R_half/R_int, R_int-R_half, all_us_int(rr), cov_theory_rate_int, ...
        all_fit_self_int(rr), all_fit_ref_int(rr));
end
% adaptive (use last 3 levels for fit)
if n_levels >= 3
    pfit_adapt = polyfit(log(cov_ref_h(end-2:end)'), log(adaptive_ref_int_err(end-2:end)), 1);
    fprintf('  %-12s  %-12s  %-14s  %-14s  %-14s  %-14.4f\n', ...
        'adaptive', 'varies', '---', '---', '---', pfit_adapt(1));
end

% Keep backward-compatible variables for the rest of the script
R_half = R_half_list_fixed(1);  % default to 0.5*R_int for plots
cov_self_int_err   = all_self_int_err(1,:)';
cov_self_int_rates = all_self_int_rates(1,:)';
cov_ref_int_err    = all_ref_int_err(1,:)';
cov_ref_int_rates  = all_ref_int_rates(1,:)';

% --- log-log fits (full domain) ---
pfit_self = polyfit(log(cov_self_h), log(cov_self_err), 1);
pfit_ref  = polyfit(log(cov_ref_h),  log(cov_ref_err),  1);
pfit_self_int = polyfit(log(cov_self_h), log(cov_self_int_err), 1);
pfit_ref_int  = polyfit(log(cov_ref_h),  log(cov_ref_int_err),  1);
fprintf('\n  Fitted slopes (full domain + default interior R_half=%.1f):\n', R_half);
fprintf('    Full domain:  self-conv = %.4f,  ref-based = %.4f\n', pfit_self(1), pfit_ref(1));
fprintf('    Interior:     self-conv = %.4f,  ref-based = %.4f\n', pfit_self_int(1), pfit_ref_int(1));
fprintf('  Theoretical (full domain)   min(4*s_min-d/2, s_min+1/2, %d) = %.4f   [s_min = %.4f]\n', 2, cov_theory_rate, us_cov);

% =========================================================================
% (D) Save last self-convergence error (levels 7,8) to text file
% =========================================================================
fname = sprintf('cov_interior_sweep_tc%d_k%.1f.txt', testcase, kappa);
fid = fopen(fname, 'w');
fprintf(fid, 'Interior domain sweep: last self-convergence error (finest pair)\n');
fprintf(fid, 'testcase=%d, kappa=%.2f, R_int=%.1f, R_ext=%.1f, max_power=%d, d=%d\n', ...
    testcase, kappa, R_int, R_ext, max_power, d);
fprintf(fid, 's_min_global=%.6f, theory_global=%.4f\n', us_cov, cov_theory_rate);
fprintf(fid, 'Full domain last self-conv err = %.6e\n\n', cov_self_err(end));

fprintf(fid, 'R_half/R_int\tdelta\t\ts_min_int\tself_err_last\n');
for rr = 1:n_Rhalf_fixed
    R_half_cur = R_half_list_fixed(rr);
    fprintf(fid, '%.2f\t\t%.2f\t\t%.6f\t%.6e\n', ...
        R_half_fracs_fixed(rr), R_int-R_half_cur, all_us_int(rr), all_self_int_err(rr, end));
end
fclose(fid);
fprintf('\n  Results saved to %s\n', fname);








%%
set(0, 'defaultLegendInterpreter','latex');
set(0, 'defaultTextInterpreter','latex');
%set the background of the figure to be white
set(0,'defaultfigurecolor',[1 1 1])

figure('Units', 'pixels', 'Position', [100 100 800 400]);
ns_plot = min(100, n_samples);              % In case n_samples < 100
idx = randperm(n_samples, ns_plot);         % Random unique indices
for k = 1:ns_plot
    plot(x_coarse_list{end}, U_l{end}(:, idx(k)))
    hold on
end
hold off
ax = gca;                 
ax.FontSize = 16;    
xlabel('$x$', 'Interpreter', 'latex', 'FontSize', 30);
ylabel('$u(x)$', 'Interpreter', 'latex', 'FontSize', 30);
title(sprintf("100 simulated samples: Case %d, $\\kappa=%.2f$",testcase,kappa),...
        'FontSize', 34)
    
    
    
    
 %%%%
 
 %%%%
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
        [x_nodes_right, ~] = generate_smooth_mesh(R_int + h_in, R_ext, N_out , 'ratio', 1.02);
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


function diagnose_asymmetry(x_nodes, R_int, s_func, sbar, kappa, ...
                            Q_ident, Q_adj, Q_far)
% Recompute local blocks for all element pairs and compare contributions
% to the leftmost interior node and its mirror. Print ranked differences.
%
% Inputs:
%  x_nodes        - full node vector (including boundaries)
%  left_p, right_p - interior domain endpoints
%  s_func, sbar, kappa - kernel parameters
%  Q_ident, Q_adj, Q_far  - quadrature orders used by assembly
%  A_full, F_full - (optional) assembled full matrices (for final check)
%
% NOTE: requires your local_identical, local_adjacent, local_far,
%       and local_far_one_sided, eval_gamma, eval_Phi_and_beta, gaussLegendre etc.
%       to be on the path.


tol_r = 1e-14;
nNodes = numel(x_nodes);
Ne = nNodes - 1;
h = diff(x_nodes);

% quadrature sets (same as your assembler)
[x01, w01] = gaussLegendre(Q_far);
[Xg, Yg] = meshgrid(x01, x01); Wg = (w01(:)*w01(:)')'; Xg = Xg(:); Yg = Yg(:); Wg = Wg(:);

[zeta_ident, wz_ident] = gaussLegendre(Q_ident);
[ZETA_ident, T_ident] = meshgrid(zeta_ident, zeta_ident); 
ZETA_ident = ZETA_ident(:); T_ident = T_ident(:); 
Wz_ident = (wz_ident(:)*wz_ident(:)')'; Wz_ident = Wz_ident(:);

[zeta_adj, wz_adj] = gaussLegendre(Q_adj);
[ZETA_adj, ETA_adj] = meshgrid(zeta_adj, zeta_adj); 
ZETA_adj = ZETA_adj(:); ETA_adj = ETA_adj(:); 
Wz_adj = (wz_adj(:)*wz_adj(:)')'; Wz_adj = Wz_adj(:);

% identify interior indices (same selection as your code)
interior_mask = (x_nodes > -R_int) & (x_nodes < R_int);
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
    elem_i_interior = (xe1 >= -R_int) && (xe0 <= R_int);
    for f = e:Ne
        xf0 = x_nodes(f); hf = h(f); xf1 = x_nodes(f+1);
        elem_j_interior = (xf1 >= -R_int) && (xf0 <= R_int);

        % skip both exterior pairs (your assembler also skipped)
        if (~elem_i_interior) && (~elem_j_interior)
            continue;
        end

        % Decide which block to compute and the DOF list it corresponds to
        if elem_i_interior && elem_j_interior
            if e == f
                B = local_identical(xe0, he, s_func, sbar, kappa, ZETA_ident, T_ident, Wz_ident, tol_r); % 2x2
                dofs = [e, e+1];
            elseif abs(e-f) == 1
                B = local_adjacent(xe0, he, xf0, hf, s_func, sbar, kappa, ZETA_adj, ETA_adj, Wz_adj, tol_r); %4x4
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
[~, idxs] = sort(abs(deltas), 'descend');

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


end
