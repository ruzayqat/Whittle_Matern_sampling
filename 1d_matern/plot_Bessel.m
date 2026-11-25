clear;
close all;

% Parameters
kappa = 0.3;
s = 0.6;
nu = (1 + 2*s) / 2;

% Range for r (small values)
r = linspace(1e-6, 0.0001, 1000);  % r in linear space for small values of r

% Modified Bessel function of the second kind
K_nu = besselk(nu, kappa * r);

% Asymptotic approximation for small r
K_nu_asymptotic = (gamma(nu) / 2) * (2 ./ (kappa * r)).^nu;  % Element-wise division and exponentiation

% Difference between the two
difference = K_nu - K_nu_asymptotic;

% Create figure with a wider aspect ratio
figure('Position', [100, 100, 1400, 600]);  % Wider figure

% Plot 1: Bessel function and its asymptotic approximation
subplot(1, 2, 1);
plot(r, K_nu, 'b-', 'LineWidth', 2); hold on;
plot(r, K_nu_asymptotic, 'r--', 'LineWidth', 2);
xlabel('r');
ylabel('$K_\nu(\kappa r)$', 'Interpreter', 'latex');
legend('Exact $K_\nu(\kappa r)$', 'Asymptotic Approximation', 'Location', 'northeast');
title('Modified Bessel Function and Asymptotic Approximation');
grid on;

% Plot 2: Difference between the Bessel function and its asymptotic approximation
subplot(1, 2, 2);
plot(r, abs(difference), 'k-', 'LineWidth', 2);
xlabel('r');
ylabel('$\left| K_\nu(\kappa r) - \text{Asymptotic} \right|$', 'Interpreter', 'latex');
title('Difference Between Exact and Asymptotic Approximation');
grid on;
