% Fractional Poisson Problem: -(-Δ)^s u = 1 in [-1,1], u = 0 outside
clear; clc;

s = 0.3;
kappa = 1e-10;
alpha = 0.5 + s;

C1 =  2^(1-(1-2*s)/2)/pi^(1/2)/abs(gamma(-s)) ;
% Discretization for y (integration variable)
Ly = 500;    % extend large enough to approximate R
Ny1 = 360000;
% a = linspace(-Ly, -1, Ny1);
% b = linspace(-1,   1, Ny2);
% c = linspace(  1,Ly, Ny1);
% 
% % Build d by dropping the first element of b and c:
% y = [ a,    b(2:end),    c(2:end) ];
% dy = y(2:end)-y(1:end-1);
% dy = [dy(1), dy];
y = linspace(-Ly, Ly, Ny1);
dy = y(2)-y(1);
% u(y) = 0 outside [-1,1]
mask_y = (y > -1) & (y < 1);  % size (1,Ny)
% Discretization for x
Nx = sum(mask_y(:));
x = linspace(-1,1,Nx);

% Build kernel
[X,Y] = meshgrid(y,x);
R = abs(X - Y);
R(R==0) = eps;   % avoid zero division

Kxy_full = C1 * kappa^(alpha) *besselk(alpha, kappa*R) ./ (R.^alpha); % (Nx x Ny)



Kxy = Kxy_full(:,mask_y);       % reduce only once

% Integral term: discrete approximation
%Integral_u = @(u) (Kxy * (u(:) * dy));   % no masking inside function

% Precompute c(x): integral of kernel over full R
c = sum(Kxy_full .* dy, 2);  % sum over all y

% Solve the linear system
A = diag( kappa^(2*s) + c ) - Kxy .* dy;  % Now Kxy matches size
b = ones(Nx,1);

u2 = A\b;

u2(1) = 0;
u2(end) = 0;
fprintf('max |u| = %.4f \n', max(abs(u2)));


% Define the spatial grid
x = linspace(-1, 1, Nx);

% 3) Compute the true C_s
%Cs = sqrt(pi)/(2^(2*s) * gamma(0.5+s) * gamma(1+s)); 
Cs = 1/gamma(1+2*s); %it seem to give the same answer as using previpus Cs
% Analytical solution
u1 = Cs * (1 - x.^2).^s;

fprintf("max|u(x)|= %.4f\n", abs(max(u1)))

% Plotting
figure;
plot(x, u1, 'b-', 'LineWidth', 2);
hold on 
plot(x, u2, 'r-', 'LineWidth', 2);
xlabel('$x$', 'Interpreter', 'latex');
ylabel('$u(x)$', 'Interpreter', 'latex');
title(['Solution to $(-\Delta)^s u = 1$ with $s = ', num2str(s), '$'], 'Interpreter', 'latex');
legend
grid on;
xlim([-1, 1]);
