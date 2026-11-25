function A_inner = system_inner(kernel, x_nodes, quad_order, max_s)
   n_intervals = length(x_nodes)-1;
   A_inner = zeros(n_intervals+1, n_intervals+1);

   [q2_i, w2_i, q2_j, w2_j] = singular_integral_quadrature(0,1,0,1,quad_order,quad_order, max_s);
   ref2_values_i = [1.-q2_i, q2_i];
   ref2_values_j = [1.-q2_j, q2_j];

   [q1_i, w1_i, q1_j, w1_j] = singular_integral_quadrature(-1,0,0,1,quad_order,quad_order, max_s);
   zero_values = zeros(length(q1_i),1);
   ref1_values_i = [-q1_i, 1.+q1_i, zero_values, zero_values];
   ref1_values_j = [zero_values, zero_values, 1-q1_j, q1_j];

   [q0_i, w0_i] = lgwt(quad_order, 0, 1);
   [q0_j, w0_j] = lgwt(quad_order, 0, 1);
   zero_values = zeros(length(q0_i),1);
   ref0_values_i = [1-q0_i, q0_i, zero_values, zero_values];
   ref0_values_j = [zero_values, zero_values, 1-q0_j, q0_j];


   for i = 1:n_intervals
     j = i;
     hi = x_nodes(i+1) - x_nodes(i);
     hj = x_nodes(j+1) - x_nodes(j);

     X_i = x_nodes(i) + hi * q2_i;
     X_j = x_nodes(j) + hj * q2_j;

     K = kernel(X_i, X_j);


     w_i_vec = w2_i * hi;
     w_j_vec = w2_j * hj;
     W = w_i_vec .* w_j_vec;

     Block_identical = zeros(2, 2);

     for ii = 1:2
       for jj = 1:2
         phi_ii_x = ref2_values_i(:, ii);
         phi_ii_y = ref2_values_j(:, ii);
         phi_jj_x = ref2_values_i(:, jj);
         phi_jj_y = ref2_values_j(:, jj);

         diff_ii = phi_ii_x - phi_ii_y;
         diff_jj = phi_jj_x - phi_jj_y;

         integrand = K .* diff_ii .* diff_jj .* W;
         Block_identical(ii, jj) = 0.5 * sum(integrand);
       end
     end
     A_inner([i,i+1], [i,i+1]) = A_inner([i,i+1], [i,i+1])  + Block_identical;

     j = i+1;

     if (j <= n_intervals)
         hi = x_nodes(i+1) - x_nodes(i);
         hj = x_nodes(j+1) - x_nodes(j);

         X_i = x_nodes(i+1) + hi * q1_i;
         X_j = x_nodes(j) + hj * q1_j;

         K = kernel(X_i, X_j);

         Block_adjacent = zeros(4, 4);
         
         w_i_vec = w1_i * hi;
         w_j_vec = w1_j * hj;
         W = w_i_vec .* w_j_vec;

         local_dofs = [i, i+1, i+1, i+2];

         for ii = 1:4
           for jj = 1:4
             phi_ii_x = ref1_values_i(:, ii);
             phi_ii_y = ref1_values_j(:, ii);
             phi_jj_x = ref1_values_i(:, jj);
             phi_jj_y = ref1_values_j(:, jj);

             diff_ii = phi_ii_x - phi_ii_y;
             diff_jj = phi_jj_x - phi_jj_y;

             integrand = K .* diff_ii .* diff_jj .* W;
             Block_adjacent(ii, jj) = sum(integrand);
             A_inner(local_dofs(ii), local_dofs(jj)) = A_inner(local_dofs(ii), local_dofs(jj)) + Block_adjacent(ii,jj);
           end
         end
     end


     for j = (i+2):n_intervals
       hi = x_nodes(i+1) - x_nodes(i);
       hj = x_nodes(j+1) - x_nodes(j);
       dof_indices = [i,i+1,j,j+1];

       X_i = x_nodes(i) + hi * q0_i;
       X_j = x_nodes(j) + hj * q0_j;
       [X_i, X_j] = ndgrid(x_nodes(i) + hi * q0_i, x_nodes(j) + hj * q0_j);
       K = kernel(X_i, X_j);

       w_i_vec = w0_i * hi;
       w_j_vec = w0_j * hj;
       W = w_i_vec * w_j_vec';

       Block_far = zeros(4, 4);

       for ii = 1:4
         for jj = 1:4
           phi_ii_x = ref0_values_i(:, ii);
           phi_ii_y = ref0_values_j(:, ii);
           phi_jj_x = ref0_values_i(:, jj);
           phi_jj_y = ref0_values_j(:, jj);

           diff_ii = phi_ii_x - phi_ii_y';
           diff_jj = phi_jj_x - phi_jj_y';

           integrand = K .* diff_ii .* diff_jj .* W;
           Block_far(ii, jj) = sum(sum(integrand));
         end
       end

       A_inner(dof_indices, dof_indices) = A_inner(dof_indices, dof_indices) + Block_far;
     end
   end
   A_inner = A_inner + A_inner';
end
