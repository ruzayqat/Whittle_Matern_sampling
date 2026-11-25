% Example script to demonstrate smooth mesh generation
clear; close all; clc;

%% Example 1: Auto-calculated ratio
fprintf('=== Example 1: Auto-calculated ratio ===\n');
[mesh1, sizes1] = generate_smooth_mesh(0, 10, 20);

figure('Position', [100, 100, 1200, 800]);

subplot(2,2,1);
plot(mesh1, zeros(size(mesh1)), 'o-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
title('Example 1: Mesh Points (auto ratio)');
xlabel('x');
ylim([-0.5, 0.5]);

subplot(2,2,2);
bar(1:length(sizes1), sizes1);
grid on;
title('Cell Sizes');
xlabel('Cell Index');
ylabel('Cell Size');

%% Example 2: Increasing cell sizes (ratio > 1)
fprintf('\n=== Example 2: Increasing cell sizes ===\n');
[mesh2, sizes2] = generate_smooth_mesh(0, 10, 15, 'ratio', 1.15);

subplot(2,2,3);
plot(mesh2, zeros(size(mesh2)), 'o-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
title('Example 2: Increasing Cell Sizes (ratio = 1.15)');
xlabel('x');
ylim([-0.5, 0.5]);

subplot(2,2,4);
bar(1:length(sizes2), sizes2);
grid on;
title('Cell Sizes');
xlabel('Cell Index');
ylabel('Cell Size');

%% Example 3: Decreasing cell sizes (ratio < 1)
fprintf('\n=== Example 3: Decreasing cell sizes ===\n');
[mesh3, sizes3] = generate_smooth_mesh(0, 10, 15, 'ratio', 0.85);

figure('Position', [150, 150, 1200, 400]);

subplot(1,2,1);
plot(mesh3, zeros(size(mesh3)), 'o-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
title('Example 3: Decreasing Cell Sizes (ratio = 0.85)');
xlabel('x');
ylim([-0.5, 0.5]);

subplot(1,2,2);
bar(1:length(sizes3), sizes3);
grid on;
title('Cell Sizes');
xlabel('Cell Index');
ylabel('Cell Size');

%% Example 4: Uniform mesh (ratio = 1)
fprintf('\n=== Example 4: Uniform mesh ===\n');
[mesh4, sizes4] = generate_smooth_mesh(0, 10, 20, 'ratio', 1.0);

figure('Position', [200, 200, 1200, 400]);

subplot(1,2,1);
plot(mesh4, zeros(size(mesh4)), 'o-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
title('Example 4: Uniform Mesh (ratio = 1.0)');
xlabel('x');
ylim([-0.5, 0.5]);

subplot(1,2,2);
bar(1:length(sizes4), sizes4);
grid on;
title('Cell Sizes');
xlabel('Cell Index');
ylabel('Cell Size');

%% Example 5: Negative domain
fprintf('\n=== Example 5: Negative domain ===\n');
[mesh5, sizes5] = generate_smooth_mesh(-5, 5, 25, 'ratio', 1.08);

figure('Position', [250, 250, 1200, 400]);

subplot(1,2,1);
plot(mesh5, zeros(size(mesh5)), 'o-', 'LineWidth', 2, 'MarkerSize', 8);
grid on;
title('Example 5: Domain from -5 to 5 (ratio = 1.08)');
xlabel('x');
ylim([-0.5, 0.5]);

subplot(1,2,2);
bar(1:length(sizes5), sizes5);
grid on;
title('Cell Sizes');
xlabel('Cell Index');
ylabel('Cell Size');

fprintf('\n=== All examples completed ===\n');