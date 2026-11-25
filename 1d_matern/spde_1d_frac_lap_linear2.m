
clear;
close all;

% Parameters
kappa = 0.3;
s = 0.6;
d = 1; 

nu = (d+2*s)/2;
constant = 2^(1 - (d - 2*s)/2) / (pi^(d/2) * gamma(-s)) * kappa^nu;

% rhs f(x)
f = @(x) sin(pi * x); 

% Mesh
N = 10*2^5; % Number of elements
x = linspace(-0.2, 1.2, N+1); 
h = x(2) - x(1); % Uniform mesh size

epsilon = min(1e-6, h/4); % Small cutoff distance to handle singularity

K = zeros(N+1, N+1);
F = zeros(N+1, 1);

% % 2-point Gauss quadrature 
% gauss_xi = [-1/sqrt(3); 1/sqrt(3)];
% gauss_w = [1; 1]; 

% 3-point Gauss quadrature 
gauss_xi = [-sqrt(3/5); 0; sqrt(3/5)];
gauss_w = [5/9; 8/9; 5/9];

Ke_local = cell(N, 1); % Store local stiffness matrices
Fe_local = cell(N, 1); % Store local load vectors
nodes_local = cell(N, 1); % Store global indices of element nodes


% First integral: k^(2s) u(x) v(x) dx dy
parfor i = 1:N
    if x(i) >= 0 && x(i+1) <= 1
        x1 = x(i); % Left endpoint of the element
        x2 = x(i+1); % Right endpoint of the element
        J_i = h / 2; % Jacobian for [x1, x2]

        % Local stiffness matrix and load vector
        Ke = zeros(2, 2);

        % Compute the local contributions using 2-point Gauss quadrature
        for q = 1:length(gauss_xi)
            % Map quadrature point to physical coordinate
            xi = gauss_xi(q);
            x_phys = (x1 + x2)/2 + (h/2)*xi;

            % Evaluate basis functions at x_phys
            phi1 = (x2 - x_phys)/h;
            phi2 = (x_phys - x1)/h;
            phi = [phi1; phi2]; % Basis functions

            % Local stiffness matrix
            Ke = Ke + gauss_w(q) * kappa^(2*s) * (phi * phi') * J_i;

        end

        % Store local contributions and global indices
        Ke_local{i} = Ke;
        nodes_local{i} = [i, i+1]; % Global indices of the element nodes
    else
        % If the element is outside [0, 1], store empty contributions
        Ke_local{i} = zeros(2, 2); % Zero contribution
        nodes_local{i} = [i, i+1]; % Global indices (still valid, but contributions are zero)
    end
end

% Assemble the global stiffness matrix
for i = 1:N
    % Get the global indices for the current element
    idx = nodes_local{i};
    % Assemble the local contributions into the global matrix
    K(idx, idx) = K(idx, idx) + Ke_local{i};
end


%right hand side:
parfor i = 1:N
    if x(i) >= 0 && x(i+1) <= 1
        x1 = x(i); % Left endpoint of the element
        x2 = x(i+1); % Right endpoint of the element
        J_i = h / 2; % Jacobian for [x1, x2]

        % Right hand side vector
        Fe = zeros(2, 1);

        % Compute the local contributions using 2-point Gauss quadrature
        for q = 1:length(gauss_xi)
            % Map quadrature point to physical coordinate
            xi = gauss_xi(q);
            x_phys = (x1 + x2)/2 + (h/2)*xi;

            % Evaluate basis functions at x_phys
            phi1 = (x2 - x_phys)/h;
            phi2 = (x_phys - x1)/h;
            phi = [phi1; phi2]; % Basis functions

            % Local load vector
            Fe = Fe + gauss_w(q) * f(x_phys) * phi * J_i;
        end

        % Store local contributions and global indices
        Fe_local{i} = Fe;
    else
        % If the element is outside [0, 1], store empty contributions
        Fe_local{i} = zeros(2, 1); % Zero contribution
    end
end



% Assemble the rhs
for i = 1:N
    % Get the global indices for the current element
    idx = nodes_local{i};
    F(idx) = F(idx) + Fe_local{i};
end


% Nonlocal term (double integral) with singularity handling
K_local_all = cell(N, 1); % Store local stiffness matrices
nodes_local_all = cell(N, 1); % Store global indices of element nodes

parfor idx_i = 1:N % Loop over elements (each element has 2 nodes)
    nu = (d + 2*s) / 2;
    i = idx_i; % Map idx_i to the first node of the element
    K_local = zeros(2, 2); % Local storage for each worker (2x2 matrix)
    x1_i = x(i); % Left endpoint of element i
    x2_i = x(i+1); % Right endpoint of element i
    J_i = h / 2; % Jacobian for [x1_i, x2_i]

    % Map Gauss points to the physical interval [x1_i, x2_i]
    xi_i = J_i * gauss_xi + (x1_i + x2_i)/2;

    for idx_j = 1:N % Loop over elements (each element has 2 nodes)
        j = idx_j; % Map idx_j to the first node of the element
        x1_j = x(j); % Left endpoint of element j
        x2_j = x(j+1); % Right endpoint of element j
        J_j = h / 2; % Jacobian for [x1_j, x2_j]

        % Map Gauss points to the physical interval [x1_j, x2_j]
        xi_j = J_j * gauss_xi + (x1_j + x2_j)/2;

        % Case I: Both elements \tau and \tau' in [0,1]
        if (x1_i >= 0 && x2_i <= 1) && (x1_j >= 0 && x2_j <= 1)
            % Compute the integral using 2-point Gauss quadrature
            for k = 1:length(gauss_xi)
                for l = 1:length(gauss_xi)
                    % Map quadrature points to physical coordinates
                    x_phys_i = xi_i(k);
                    x_phys_j = xi_j(l);

                   % In the assembly loop:
                    % Compute distance |x - y|
                    if abs(x_phys_i - x_phys_j) < epsilon
                        % Use singular quadrature for near-singular case
                        [r_quad, w_quad] = bessel_singular_quadrature(nu, d/2 + s, kappa, epsilon, 10);
                        
                        for q = 1:length(r_quad)
                            r = r_quad(q);
                            
                            % Evaluate basis functions at x_phys_i ± r (depending on relative position)
                            % Here we need to carefully handle the evaluation points
                            if x_phys_i < x_phys_j
                                x_eval_i = x_phys_i + r/2;
                                x_eval_j = x_phys_j - r/2;
                            else
                                x_eval_i = x_phys_i - r/2;
                                x_eval_j = x_phys_j + r/2;
                            end
                            
                            % Evaluate basis functions at evaluation points
                            phi1_i = (x2_i - x_eval_i)/h;
                            phi2_i = (x_eval_i - x1_i)/h;
                            phi_i = [phi1_i; phi2_i];
                            
                            phi1_j = (x2_j - x_eval_j)/h;
                            phi2_j = (x_eval_j - x1_j)/h;
                            phi_j = [phi1_j; phi2_j];
                            
                            %fprintf('phi_i = [%e, %e], phi_j = [%e, %e]\n', phi1_i, phi2_i, phi1_j, phi2_j);
                            % Compute interaction term
                            interaction = (phi_i - phi_j) * (phi_i - phi_j)';
                            % Local contribution
                            K_local = K_local + constant * w_quad(q) * interaction * J_i * J_j;
                        end
                    else
                        r = abs(x_phys_i - x_phys_j); % Regular case
                        
                        % Evaluate the kernel
                        kernel = constant * besselk(nu, kappa * r) / r^(d/2 + s);
                        % Evaluate basis functions at x_phys_i and x_phys_j
                        phi1_i = (x2_i - x_phys_i)/h;
                        phi2_i = (x_phys_i - x1_i)/h;
                        phi_i = [phi1_i; phi2_i];

                        phi1_j = (x2_j - x_phys_j)/h;
                        phi2_j = (x_phys_j - x1_j)/h;
                        phi_j = [phi1_j; phi2_j];
                        interaction = (phi_i - phi_j) * (phi_i - phi_j)';  
                        % Local contribution to the stiffness matrix
                        K_local = K_local + ...
                            gauss_w(k) * gauss_w(l) * kernel * interaction * J_i * J_j;
                    end
                end
            end
        end

        % Case II: element \tau in [0,1] but element \tau' in [-0.2,0]U[1,1.2]
        if (x1_i >= 0 && x2_i <= 1) && (x2_j <= 0 || x1_j >= 1)
            % Compute the integral using 2-point Gauss quadrature
            for k = 1:length(gauss_xi)
                for l = 1:length(gauss_xi)
                    % Map quadrature points to physical coordinates
                    x_phys_i = xi_i(k);
                    x_phys_j = xi_j(l);

                    % Compute distance |x - y|
                    if abs(x_phys_i - x_phys_j) < epsilon
                        % Use singular quadrature for near-singular case
                        [r_quad, w_quad] = bessel_singular_quadrature(nu, d/2 + s, kappa, epsilon, 10);
                        
                        for q = 1:length(r_quad)
                            r = r_quad(q);
                            
                            % Evaluate basis functions at x_phys_i ± r (depending on relative position)
                            if x_phys_i < x_phys_j
                                x_eval_i = x_phys_i + r/2;
                                x_eval_j = x_phys_j - r/2;
                            else
                                x_eval_i = x_phys_i - r/2;
                                x_eval_j = x_phys_j + r/2;
                            end
                            
                            % Evaluate basis functions at evaluation points
                            phi1_i = (x2_i - x_eval_i)/h;
                            phi2_i = (x_eval_i - x1_i)/h;
                            phi_i = [phi1_i; phi2_i];
                            
                            phi1_j = (x2_j - x_eval_j)/h;
                            phi2_j = (x_eval_j - x1_j)/h;
                            phi_j = [phi1_j; phi2_j];
                            
                            % Compute interaction term (different from Case I)
                            interaction = phi_i * phi_i';
                            
                            % Local contribution
                            K_local = K_local + constant * w_quad(q) * interaction * J_i * J_j;
                        end
                    else
                        r = abs(x_phys_i - x_phys_j); % Regular case
                        
                        % Evaluate the kernel
                        kernel = constant * besselk(nu, kappa * r) / r^(d/2 + s);
                        
                        % Evaluate basis functions at x_phys_i and x_phys_j
                        phi1_i = (x2_i - x_phys_i)/h;
                        phi2_i = (x_phys_i - x1_i)/h;
                        phi_i = [phi1_i; phi2_i];
    
                        phi1_j = (x2_j - x_phys_j)/h;
                        phi2_j = (x_phys_j - x1_j)/h;
                        phi_j = [phi1_j; phi2_j];
                        % Interaction term (different from Case I)
                        interaction = phi_i * phi_i';
                        
                        % Local contribution to the stiffness matrix
                        K_local = K_local + ...
                            gauss_w(k) * gauss_w(l) * kernel * interaction * J_i * J_j;
                    end
                end
            end
        end


        % Case III: element \tau in [-0.2,0]U[1,1.2] and element \tau' in [0,1]
        if (x1_i >= 1 || x2_i <= 0) && (x1_j >= 0 && x2_j <= 1)
            % Compute the integral using 2-point Gauss quadrature
            for k = 1:length(gauss_xi)
                for l = 1:length(gauss_xi)
                    % Map quadrature points to physical coordinates
                    x_phys_i = xi_i(k);
                    x_phys_j = xi_j(l);

                    % Compute distance |x - y|
                    if abs(x_phys_i - x_phys_j) < epsilon
                        % Use singular quadrature for near-singular case
                        [r_quad, w_quad] = bessel_singular_quadrature(nu, d/2 + s, kappa, epsilon, 10);
                        
                        for q = 1:length(r_quad)
                            r = r_quad(q);
                            
                            % Evaluate basis functions at x_phys_i ± r (depending on relative position)
                            if x_phys_i < x_phys_j
                                x_eval_i = x_phys_i + r/2;
                                x_eval_j = x_phys_j - r/2;
                            else
                                x_eval_i = x_phys_i - r/2;
                                x_eval_j = x_phys_j + r/2;
                            end
                            
                            % Evaluate basis functions at evaluation points
                            phi1_i = (x2_i - x_eval_i)/h;
                            phi2_i = (x_eval_i - x1_i)/h;
                            phi_i = [phi1_i; phi2_i];
                            
                            phi1_j = (x2_j - x_eval_j)/h;
                            phi2_j = (x_eval_j - x1_j)/h;
                            phi_j = [phi1_j; phi2_j];
                            
                            % Compute interaction term (different from Cases I and II)
                            interaction = phi_j * phi_j';
                            
                            % Local contribution
                            K_local = K_local + constant * w_quad(q) * interaction * J_i * J_j;
                        end
                    else
                        r = abs(x_phys_i - x_phys_j); % Regular case
                        
                        % Evaluate the kernel
                        kernel = constant * besselk(nu, kappa * r) / r^(d/2 + s);
                        
                        % Evaluate basis functions at x_phys_i and x_phys_j
                        phi1_i = (x2_i - x_phys_i)/h;
                        phi2_i = (x_phys_i - x1_i)/h;
                        phi_i = [phi1_i; phi2_i];
    
                        phi1_j = (x2_j - x_phys_j)/h;
                        phi2_j = (x_phys_j - x1_j)/h;
                        phi_j = [phi1_j; phi2_j];

                        % Interaction term (different from Cases I and II)
                        interaction = phi_j * phi_j';
                        
                        % Local contribution to the stiffness matrix
                        K_local = K_local + ...
                            gauss_w(k) * gauss_w(l) * kernel * interaction * J_i * J_j;
                    end
                end
            end
        end
    end

    % Store local contributions and global indices
    K_local_all{idx_i} = K_local;
    nodes_local_all{idx_i} = [i, i+1]; % Global indices of the element nodes
end

% Assemble the global stiffness matrix
for idx_i = 1:N
    % Get the global indices for the current element
    idx = nodes_local_all{idx_i};

    % Assemble the local contributions into the global matrix
    K(idx, idx) = K(idx, idx) + K_local_all{idx_i};
end

fprintf('N = %d, ||K|| = %e\n', N, norm(K, 'fro'));

% Identify indices corresponding to the interior domain [0, 1]
interior_indices = find(x >= 0 & x <= 1);

% Extract the submatrix and subvector for the interior domain
K_interior = K(interior_indices, interior_indices);
F_interior = F(interior_indices);

% Solve the system for the interior domain
U_interior = K_interior \ F_interior;

% Reconstruct the full solution
U = zeros(N+1, 1);
U(interior_indices) = U_interior;


% Plot the solution
figure;
plot(x, U, '-', 'LineWidth', 3, 'DisplayName', 'U');
hold on;
x1 = linspace(0, 1, 10000);
plot(x1, f(x1), 'r-', 'LineWidth', 3, 'DisplayName', 'f(x)');
xlabel('x');
ylabel('u(x)');
title('Approximate Solution with Linear FEM');
grid on;
legend('show');

fprintf("U(0.5) = %.5f\n", U((end-1)/2));

%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [x,w]=lgwt(N,a,b)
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

% Singular quadrature rule (include C)
function [r, w] = bessel_singular_quadrature(nu, alpha, kappa, epsilon, n_points)
    C = (gamma(nu)/2) * (2/kappa)^nu;  % Precompute constant
    [t, wt] = lgwt(n_points, 0, 2);    % Gauss-Legendre points/weights on [0, infty]
    r = epsilon * exp(-t);              % Map to r ∈ (0, epsilon]
    w = C * epsilon^(1 - nu - alpha) * wt .* exp(-(1 - nu - alpha) * t);
end
