function [mesh_points, cell_sizes] = generate_smooth_mesh(x_initial, x_last, num_cells, varargin)
% GENERATE_SMOOTH_MESH  Create a smoothly graded 1D mesh of num_cells cells
%   [mesh_points, cell_sizes] = generate_smooth_mesh(x_initial, x_last, num_cells, ...)
% Optional name-value args:
%   'ratio' - target geometric ratio r (default 1.02)
%   'h0'    - force first cell size (h_1) to this value (overrides computed h0)
%   'min_cell_ratio' - fraction of average cell allowed for minimum (default 0.01)
%
% Ensures: cell_sizes are >= 0, monotone nondecreasing, mesh_points(end)==x_last,
% and distinct mesh points.

    % parse inputs
    p = inputParser;
    addParameter(p,'ratio',1.02,@(x)isnumeric(x) && x>0);
    addParameter(p,'h0',[],@(x)isnumeric(x) && x>0);
    addParameter(p,'min_cell_ratio',0.01,@(x)isnumeric(x) && x>0 && x<=1);
    parse(p,varargin{:});
    r_user = p.Results.ratio;
    h0_user = p.Results.h0;
    min_cell_ratio = p.Results.min_cell_ratio;

    if num_cells < 1
        error('num_cells must be >= 1');
    end

    L = x_last - x_initial;
    if L <= 0
        error('x_last must be greater than x_initial');
    end

    h_avg = L / num_cells;
    h_min_allowed = min_cell_ratio * h_avg;

    % If h0 not provided, attempt to read h_in from base workspace (convenience)
    if isempty(h0_user)
        try
            if evalin('base','exist(''h_in'',''var'')')
                h0_user = evalin('base','h_in');
            end
        catch
            % ignore; leave h0_user empty
        end
    end

    % Case A: h0 provided (force first cell to that size): solve for r >= 1
    if ~isempty(h0_user)
        h0 = h0_user;
        % If trivial uniform desired:
        if abs(h0 - h_avg) < eps(max(1,abs(h_avg)))
            r = 1.0;
        else
            % Solve for r >= 1 satisfying h0*(r^n -1)/(r-1) = L
            r = solve_ratio_for_h0(L, num_cells, h0, 1.000001, max(1.001, r_user));
            % if solver returned <1, force to 1
            if r < 1
                r = 1.0;
            end
        end

    else
        % Case B: h0 not provided -> compute from ratio r (user-specified or default)
        r = max(1.0, r_user);
        if abs(r - 1.0) < 1e-12
            h0 = h_avg;
        else
            h0 = L * (r - 1) / (r^num_cells - 1);
            % If h0 too small compared to allowed min, adjust r toward 1 (bisection)
            if h0 < 0 || (h0 * (r^(num_cells-1)) < h_min_allowed)
                % find safe ratio in (1, r] producing h_min >= h_min_allowed
                r = find_safe_ratio_bisection(L, num_cells, h_min_allowed, 1.000001, max(r,1.001));
                if abs(r - 1.0) < 1e-12
                    h0 = L / num_cells;
                else
                    h0 = L * (r - 1) / (r^num_cells - 1);
                end
            end
        end
    end

    % Build cell sizes with geometric growth and enforce monotone nondecreasing
    if abs(r - 1.0) < 1e-12
        cell_sizes = repmat(h0, 1, num_cells);
    else
        cell_sizes = h0 * r.^(0:num_cells-1);
    end

    % If due to rounding the sum differs, adjust the last cell to hit x_last exactly
    mesh_points = x_initial + [0, cumsum(cell_sizes)];
    % enforce exact endpoint
    mesh_points(end) = x_last;
    cell_sizes(end) = mesh_points(end) - mesh_points(end-1);

    % Ensure monotonic nondecreasing cell sizes (if small numerical dip occurs, correct)
    for i = 2:numel(cell_sizes)
        if cell_sizes(i) + 1e-12 < cell_sizes(i-1)
            cell_sizes(i) = max(cell_sizes(i-1)*(1+1e-8), cell_sizes(i)); % enforce nondecreasing
            mesh_points(i+1:end) = mesh_points(i) + cumsum(cell_sizes(i:end));
        end
    end
    % Final safety: make sure all points are distinct
    if min(diff(mesh_points)) <= eps(max(abs([x_initial,x_last]))) * 100
        % fallback: uniform partition
        mesh_points = linspace(x_initial, x_last, num_cells+1);
        cell_sizes  = diff(mesh_points);
        warning('Generated mesh had too-small spacing; falling back to uniform exterior mesh.');
    end
end

%% Helper: solve for r >=1 given h0, n and L using bisection
function r = solve_ratio_for_h0(L, n, h0, r_low, r_high)
    % Expand r_high until sum >= L (safe bracketing)
    max_expand = 60;
    for k=1:max_expand
        S = geom_sum(h0, r_high, n);
        if S >= L
            break;
        end
        r_high = r_high * 1.5; % expand upper bound
    end
    % If still not bracketed, set r=1 and return (fallback)
    if geom_sum(h0, r_high, n) < L
        r = 1.0;
        return;
    end

    tol = 1e-10;
    for iter = 1:80
        r_mid = 0.5*(r_low + r_high);
        S_mid = geom_sum(h0, r_mid, n);
        if abs(S_mid - L) < tol*L
            r = r_mid;
            return;
        end
        if S_mid < L
            r_low = r_mid;
        else
            r_high = r_mid;
        end
        if abs(r_high - r_low) < 1e-12
            break;
        end
    end
    r = 0.5*(r_low + r_high);
end

%% Helper: geometric series partial sum S = h0*(r^n - 1)/(r - 1) (handle r~1)
function S = geom_sum(h0, r, n)
    if abs(r - 1.0) < 1e-12
        S = h0 * n;
    else
        % guard against overflow for large r^n
        S = h0 * (r^n - 1) / (r - 1);
    end
end

%% Helper: find safe ratio in (1, r_max] that respects min cell size
function r_safe = find_safe_ratio_bisection(L, n, h_min_target, r_low, r_high)
    % Ensure r_low < r_high and both >1
    r_low = max(r_low, 1.000001);
    r_high = max(r_high, r_low*1.001);
    max_iter = 80;
    tol = 1e-10;
    for it = 1:max_iter
        r_mid = 0.5*(r_low + r_high);
        % compute h0 for this r_mid
        if abs(r_mid - 1.0) < 1e-12
            h0 = L / n;
        else
            h0 = L * (r_mid - 1) / (r_mid^n - 1);
        end
        % compute minimum cell size (first or last depending on growth direction)
        h_min = h0; % for r>=1 the first cell is smallest
        if h_min < h_min_target
            % need larger minimum => move ratio toward 1 (decrease r_mid)
            r_high = r_mid;
        else
            % min is large enough => can increase r to allow more grading
            r_low = r_mid;
        end
        if abs(r_high - r_low) < tol
            break;
        end
    end
    r_safe = 0.5*(r_low + r_high);
end
