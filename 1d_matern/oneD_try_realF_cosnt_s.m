clc
clear;
close all;
t1 = tic;
% Parameters
left_p = -1;
right_p = 1;
ex_left_p = left_p + -100;
ex_right_p = right_p +100;
max_pow= 9;
min_pow = 6;
d = 1;       % Dimension
s = 0.5;
alpha = d/2+s;
kappa = 1e-10;
             % Small cutoff
          % Quadrature points for near and far field

% Constants
C1 = 1/2 * (2^(1 - (d - 2 * s)/2)) / (pi^(d/2) * abs(gamma(-s))) * kappa^alpha;
C2 = gamma(alpha) / 2 * (2 / kappa)^alpha;

%In C1 the -2 comes from the original Kernel


% Evaluate and f(x)
f = @(x) ones(size(x)); %x-x.^2;      % Right-hand side f(x) = 1

U_final = cell(max_pow-min_pow+1,1);
Cond_final = zeros(max_pow-min_pow+1,1);
for power = min_pow:max_pow
    N = 2^power;
    % Mesh
    h = 1/N;
    epsilon = 1e-2 * h; 
    x_nodes = [linspace(ex_left_p, left_p-h, 3*power),linspace(left_p, right_p, N+1), linspace(right_p+h, ex_right_p, 3*power)];  % Extended domain
    N = N + 3*power + 3*power;
    % Connectivity (mapping of global degrees of freedom to local elements)
    nodes = [1:N; 2:N+1]';
    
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
    
    % Preallocate cells for local force
    F_local_cells = cell(N, 1);  % Local force vectors, size (2,)
    for e = 1:N
        F_local_cells{e} = zeros(2, 1);
    end
    % Assembly - local force
    parfor e = 1:N
        xi0 = x_nodes(nodes(e, 1));
        xi1 = x_nodes(nodes(e, 2));
        
        % Initialize local force
        Fe = zeros(2, 1);
        
        [gauss_xi, gauss_w] = lgwt(3, xi0, xi1);
        % Quadrature integration for local Mass 
        for q = 1:3
            x_phys = gauss_xi(q);
            phi_vals = phi_linear(x_phys, xi0, xi1, left_p, right_p);  % Basis function values

            % Local force vector (f(x) term)
            Fe = Fe + gauss_w(q) * f(x_phys) * phi_vals;
        end
    
        % Store the local force
        F_local_cells{e} = Fe;
    end
    
    % Assemble global F from local contributions
    F = zeros(N+1, 1);
    for e = 1:N
        F(nodes(e, :)) = F(nodes(e, :)) + F_local_cells{e};
    end
    
    %% Assembly - Nonlocal term with PV regularization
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
                [qi, wi] = lgwt(12, xi0, xi1);
                [qj, wj] = lgwt(13, xj0, xj1);
            else
                [qj, wj] = lgwt(9, xj0, xj1);
            end
    
            for q = 1:length(qi)
                x_i_q = qi(q);
                
                for l = 1:length(qj)
                    x_j_l = qj(l);
                    r = abs(x_i_q - x_j_l);
                   
                    % Basis function values
                    phi_i_x = phi_linear(x_i_q, xi0, xi1, left_p, right_p);  % [2x1]
                    phi_i_y = phi_linear(x_j_l, xi0, xi1, left_p, right_p);  % [2x1]
                    phi_j_x = phi_linear(x_i_q, xj0, xj1, left_p, right_p);  % [2x1]
                    phi_j_y = phi_linear(x_j_l, xj0, xj1, left_p, right_p);  % [2x1]
                    phi_i = [phi_i_x; phi_j_x];% [4x1]
                    phi_j = [phi_i_y; phi_j_y]; % [4x1]
                    % Compute differences
                    %diff = phi_i - phi_j;  % [4x1]
                    %gmat = diff * diff';  % [4x4]
                    diff_phi_i = [phi_i_x(1) - phi_i_y(1);
                                    phi_i_x(1) - phi_i_y(2);
                                    phi_i_x(2) - phi_i_y(1);
                                    phi_i_x(2) - phi_i_y(2)];

                    diff_phi_j = [phi_j_x(1) - phi_j_y(1);
                                    phi_j_x(1) - phi_j_y(2);
                                    phi_j_x(2) - phi_j_y(1);
                                    phi_j_x(2) - phi_j_y(2)];

                    gmat = diff_phi_i * diff_phi_j.';

                    
                    % Outer product to get 2x2 matrix
                    
                    % Kernel computation
                    if r < epsilon
                        % PV regularization term [2x2 matrix]
    %                     grad_term = (grad_phi' * grad_phi) * r^(2 - 2*alpha);
    %                     kernel = C1*(besselk(alpha, kappa*r)/r^alpha - C2 * grad_term);
                        kernel = C2/r^(2*alpha);
                    else
                        % Standard kernel [scalar]
                        kernel = besselk(alpha, kappa*r)/r^alpha;
                    end
                    %kernel = C1*besselk(alpha, kappa*r)/r^alpha;
                    % Compute full 2x2 contribution matrix
                    weight = wi(q) * wj(l);%* (h/2)^2;
                    contribution = weight * C1 * kernel * gmat;  % Element-wise multiply
    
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
    
    
    % Solve the system (K + S) U = F for the interior points (within [0, 1])
    interior = find(x_nodes >= left_p & x_nodes <= right_p);  % Indices for the interior points
    

    
    % Solve only for interior points
    A = K + S;
    disp(size(A(interior, interior)));
    disp(cond(A(interior, interior)));
    U = A(interior, interior) \ F(interior);



    
    
    fprintf('Max |u| = % .3e \n', max(abs(U)))
    U_final{power-min_pow+1}=U;
    Cond_final(power-min_pow+1) = cond(A(interior, interior));
end

% Plot the solution
% figure;
% plot(x_nodes, U, 'k-', 'LineWidth', 3, 'DisplayName', 'Numerical solution');
% xlabel('$x$', 'Interpreter', 'latex');
% ylabel('$U(x)$', 'Interpreter', 'latex');
% title('Solution of the Nonlocal Fractional PDE');
% grid on;
% legend;

%%
k = max_pow-min_pow+1;
% Assume U is (N+1)-by-k, cond_nums is 1-by-k or k-by-1
N_values = 2.^((1:k) + min_pow-1); % N = 2^(i + 6)
powers = (1:k) + min_pow-1;        % Exponents for 2^...

colors = lines(k);         % Get k distinguishable colors
cond_ratios = Cond_final(2:end)./Cond_final(1:end-1);
% Set up the figure
figure('Units', 'normalized', 'Position', [0.1, 0.3, 0.5, 0.7]);

for i = 1:k
    N = N_values(i);
    h = 1/N;
    x = linspace(left_p, right_p, N+1);
    plot(x, U_final{i}, 'Color', colors(i,:), 'LineWidth', 2, ...
        'DisplayName', sprintf('$N = 2^{%d}$', powers(i)));
    hold on;
end
xlabel('x');
ylabel('Solution');
title('Solution curves for different N');
legend('show', 'Interpreter', 'latex');
grid on;
hold off;




fprintf("Time needed: %.4f seconds \n", toc(t1))


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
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
        phi = [0; 0]; %U = 0 outside interior Omega
    else
        phi = [(x1 - x)/(x1 - x0); 
               (x - x0)/(x1 - x0)];
    end
end