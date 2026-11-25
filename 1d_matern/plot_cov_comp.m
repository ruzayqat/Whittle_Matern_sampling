function [bad_x_num, bad_x] = plot_cov_comp(lower,upper, var, r, power,...,
    kappa_low, kappa_up, s_low, s_up)
close all
left_p = -r;
right_p = r;
d=1;
nu_low = (s_low - 0.25) * 2;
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

