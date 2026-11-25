clc
clear;
close all;

if ~exist('export_fig-master', 'dir')
    url = 'https://github.com/altmany/export_fig/archive/refs/heads/master.zip';
    outfilename = websave([pwd,'/export_fig-master'],url);
    unzip('export_fig-master.zip')
end
addpath([pwd,'/export_fig-master'])

left_p = -50;
right_p = 50;
ex_left_p = left_p + -1000;
ex_right_p = right_p +1000;
n_samples = 2000;
rho = 20;
nu_low = 0.5;
kappa_low = sqrt(8*nu_low)/rho;
nu_up = 1.0;
kappa_up = sqrt(8*nu_up)/rho;
nu_var = 0.75;
kappa_var = (kappa_low+kappa_up)/2;
power = 10;
N = 2^power;
x = linspace(left_p, right_p, N+1);  % Extended domain
C_low = readmatrix("C_lower_s.txt");
C_upper = readmatrix("C_upper_s.txt");
C_var = readmatrix("C_var_s.txt");
left = N/4+1;
mid = N/2+1;
right = 3*N/4+1;
%%
figure('Units', 'pixels', 'Position', [100 100 1000 500]);
leg1= sprintf('$s=\\underline{s}=0.5,\\, \\nu=%.2f,\\, \\kappa = %.3f$',nu_low, kappa_low);
plot(x,C_low(left,:), 'b', 'LineWidth', 2)
hold on
leg2 = sprintf('$s=\\overline{s}=0.75,\\, \\nu=%.2f,\\, \\kappa = %.3f$',nu_up, kappa_up);
plot(x,C_upper(left,:), 'r', 'LineWidth', 2)
hold on
leg3 = sprintf('$s=\\underline{s}\\chi_{[-50,0]}+\\overline{s} \\chi_{(0,50]},\\, \\nu=%.2f,\\, \\kappa = %.3f$',nu_var, kappa_var);
plot(x,C_var(left,:), 'k', 'LineWidth', 2)
hold off
ax = gca;                 
ax.FontSize = 12;
legend('show',{leg1, leg2, leg3},'Interpreter','latex','FontSize',16);
title('Left Point - Covariance Comparison', 'FontSize',18)
export_fig(sprintf('Figures/left_cov_comp_level%d_nsamples%d.pdf', power, n_samples), '-pdf', '-painters')


figure('Units', 'pixels', 'Position', [200 100 1000 500]);
plot(x,C_low(mid,:), 'b', 'LineWidth', 2)
hold on
plot(x,C_upper(mid,:), 'r', 'LineWidth', 2)
hold on
plot(x,C_var(mid,:), 'k', 'LineWidth', 2)
hold off
ax = gca;                 
ax.FontSize = 12;
legend('show',{leg1, leg2, leg3},'Interpreter','latex','FontSize',16, 'Location', 'NorthWest');
title('Middle Point - Covariance Comparison', 'FontSize',18)
export_fig(sprintf('Figures/middle_cov_comp_level%d_nsamples%d.pdf', power, n_samples), '-pdf', '-painters')



figure('Units', 'pixels', 'Position', [300 100 1000 500]);
plot(x,C_low(right,:), 'b', 'LineWidth', 2)
hold on
plot(x,C_upper(right,:), 'r', 'LineWidth', 2)
hold on
plot(x,C_var(right,:), 'k', 'LineWidth', 2)
hold off
ax = gca;                 
ax.FontSize = 12;
legend('show',{leg1, leg2, leg3},'Interpreter','latex','FontSize',16, 'Location', 'NorthWest');
title('Right Point - Covariance Comparison', 'FontSize',18)
export_fig(sprintf('Figures/right_cov_comp_level%d_nsamples%d.pdf', power, n_samples), '-pdf', '-painters')

