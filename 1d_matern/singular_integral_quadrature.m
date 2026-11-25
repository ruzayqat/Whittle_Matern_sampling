function [qi,wi,qj,wj] = singular_integral_quadrature(ai,bi,aj,bj,order1,order2, max_order)
% this function computes the quadrature points and weights for a singular integral
% on the interval [ai,bi] x [aj,bj]
% using the Gauss-Legendre quadrature rule based on a modified Duffy transformation
%
% Inputs:
%   ai, bi: endpoints of the first interval
%   aj, bj: endpoints of the second interval
%   order1: order of the quadrature rule for the first interval
%   order2: order of the quadrature rule for the second interval
%   max_order: parameter to control the singularity of the kernel
%
% Outputs:
%   qi: quadrature points for the first interval
%   wi: quadrature weights for the first interval
%   qj: quadrature points for the second interval
%   wj: quadrature weights for the second interval
%

case_flag = false;

% Check they are valid intervals
if (ai >= bi || aj >= bj)
    error('Invalid intervals: [ai, bi] and [aj, bj] must be valid intervals.');
end

% Compute how may shared vertices there are
% Check if the intervals are valid
n_shared_vertices = 0;
if (ai == aj && bi == bj)
    n_shared_vertices = 2;
end

if (bi == aj || bj == ai)
    n_shared_vertices = 1;
end


if (n_shared_vertices == 0)
    % No shared vertices
    % Compute the quadrature points and weights for the first interval
    [qi_temp, wi_temp] = lgwt(order1, ai, bi);
    % Compute the quadrature points and weights for the second interval
    [qj_temp, wj_temp] = lgwt(order2, aj, bj);
    n1 = length(qi_temp);
    n2 = length(qj_temp);
    quad_size = n1 * n2;
    qi = zeros(1, quad_size);
    qj = zeros(1, quad_size);
    wi = zeros(1, quad_size);
    wj = zeros(1, quad_size);
    for i = 1 : n1
       for j = 1 : n2
            qi ((i -1) * n2 + j) = qi_temp(i);
            qj ((i -1) * n2 + j) = qj_temp(j);
            wi ((i -1) * n2 + j) = wi_temp(i);
            wj ((i -1) * n2 + j) = wj_temp(j);
       end
    end
end

if (n_shared_vertices == 1)
% One shared vertex
    % We first consider the the quadrature when the singularity is the origin
    % and then we shift the quadrature points and weights to the correct
    % location
    % We shall first subdivide the unit square by two triangles and apply the
    % Duffy transformation separately.
    % The quadrature points and weights for the first triangle

    % Initialize the quadrature points and weights
    [q_zeta, w_zeta] = lgwt(order1, 0, 1);
    [q_eta, w_eta] = lgwt(order2, 0, 1);

    n1 = length(q_zeta);
    n2 = length(q_eta);

    qx1_hat = zeros(n1*n2, 1);
    qy1_hat = zeros(n1*n2, 1);
    w1_hat = zeros(n1*n2, 1);
    % Apply the Duffy transformation for the first triangle
    for i = 1:n1
        zeta_pow = q_zeta(i)^(1./(3-2*max_order));
        for j = 1:n2
            qx1_hat((i-1)*n2+j) = zeta_pow;
            qy1_hat((i-1)*n2+j) = q_eta(j) * zeta_pow;
            w1_hat((i-1)*n2+j) = w_zeta(i) * w_eta(j) * zeta_pow ...
                / (3-2*max_order) * q_zeta(i)^(1./(3-2*max_order)-1);
        end %q_zeta^((2*max_order - 1)/(3-2*max_order))
    end

    qx2_hat = zeros(n1*n2, 1);
    qy2_hat = zeros(n1*n2, 1);
    w2_hat = zeros(n1*n2, 1);
    % Apply the Duffy transformation for the second triangle
    for j = 1:n2
        eta_pow = q_eta(j)^(1./(3-2*max_order));
        for i = 1:n1
            qx2_hat((i-1)*n2+j) = q_zeta(i) * eta_pow;
            qy2_hat((i-1)*n2+j) = eta_pow;
            w2_hat((i-1)*n2+j) = w_zeta(i) * w_eta(j) * eta_pow ...
                / (3-2*max_order) * q_eta(j)^(1./(3-2*max_order)-1);
        end %q_eta^((2*max_order - 1)/(3-2*max_order))
    end

    qx_hat = [qx1_hat; qx2_hat];
    qy_hat = [qy1_hat; qy2_hat];
    w_hat = [w1_hat; w2_hat];
    % Shift the quadrature points and weights to the correct location
    if (ai == bj)
        qi = qx_hat * (bi - ai) + ai;
        qj = qy_hat * (aj - bj) + bj;
        wi = w_hat * (bi - ai);
        wj = -ones(1, 2*n1*n2) * (aj - bj);
        wj = wj';
    else
        qi = qx_hat * (ai - bi) + bi;
        qj = qy_hat * (bj - aj) + aj;
        wi = -w_hat * (ai - bi);
        wj = ones(1, 2*n1*n2) * (bj - aj);
        wj = wj';
    end
end

if(n_shared_vertices == 2)
    % One shared vertex
    % We first consider the the quadrature when the singularity is the origin
    % and then we shift the quadrature points and weights to the correct
    % location
    % We shall first subdivide the unit square by two triangles and apply the
    % Duffy transformation separately.
    % The quadrature points and weights for the first triangle

    % Initialize the quadrature points and weights
    [q_zeta, w_zeta] = lgwt(order1, 0, 1);
    [q_t, w_t] = lgwt(order2, 0, 1);

    n1 = length(q_zeta);
    n2 = length(q_t);

    qx1_hat = zeros(n1*n2, 1);
    qy1_hat = zeros(n1*n2, 1);
    w1_hat = zeros(n1*n2, 1);
    % Apply the Duffy transformation for the first triangle
    for i = 1:n1
        zeta_pow = q_zeta(i)^(1./(3-2*max_order));
        for j = 1:n2
            s = 1 - q_t(j)^(1./(2-2*max_order));
            qx1_hat((i-1)*n2+j) = zeta_pow;
            qy1_hat((i-1)*n2+j) = s * zeta_pow;
            w1_hat((i-1)*n2+j) = w_zeta(i) * w_t(j) * zeta_pow ...
                / (3-2*max_order) * q_zeta(i)^(1./(3-2*max_order)-1) ...
                / (2 - 2*max_order) * q_t(j)^(1./(2-2*max_order)-1);
        end %q_zeta^((2*max_order - 1)/(3-2*max_order))
            % *q_t^ ((2*max_order - 1)/(2-2*max_order))
    end

    qx2_hat = zeros(n1*n2, 1);
    qy2_hat = zeros(n1*n2, 1);
    w2_hat = zeros(n1*n2, 1);
    % Apply the Duffy transformation for the second triangle
    for j = 1:n2
        t = q_t(j)^(1./(3-2*max_order));
        for i = 1:n1
            s = 1 - q_zeta(i)^(1./(2-2*max_order));
            qx2_hat((i-1)*n2+j) = s * t;
            qy2_hat((i-1)*n2+j) = t;
            w2_hat((i-1)*n2+j) = w_zeta(i) * w_t(j) * t ...
                / (3-2*max_order) * q_t(j)^(1./(3-2*max_order)-1) ...
                / (2 - 2*max_order) * q_zeta(i)^(1./(2-2*max_order)-1);
        end
    end

    qx_hat = [qx1_hat; qx2_hat];
    qy_hat = [qy1_hat; qy2_hat];
    w_hat = [w1_hat; w2_hat];
    % Shift the quadrature points and weights to the correct location

    qi = qx_hat * (bi - ai) + ai;
    qj = qy_hat * (bj - aj) + aj;
    wi = w_hat * (bi - ai);
    wj = ones(1, 2*n1*n2) * (bj - aj);
    wj = wj';
end

end

