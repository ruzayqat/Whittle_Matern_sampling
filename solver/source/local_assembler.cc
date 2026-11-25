// ---------------------------------------------------------------------
// local_assembler.cc
//
// Wenyu Lei
// Jan 5, 2023
// ---------------------------------------------------------------------

#include "FractionalVO/local_assembler.h"

#include "FractionalVO/be_integration.h"
#include "FractionalVO/variable_kernel.h"
// for computing Gamma and modified Bessel function of second type
#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>


namespace FDAssembler
{
  using namespace dealii;

  namespace
  {
    // This routine returns the pair of Jacobians of the affine mapping
    // to cell_i and cell_j so that the shared vertex are mapped to origin
    // (0,0) in the reference triangle.
    std::pair<Tensor<2, 2>, Tensor<2, 2>>
    compute_be_quad_point_vertex(
      std::vector<Point<2>>                              &i_unit,
      std::vector<Point<2>>                              &j_unit,
      std::vector<Point<2>>                              &i_cell,
      std::vector<Point<2>>                              &j_cell,
      const typename DoFHandler<2>::active_cell_iterator &cell_i,
      const typename DoFHandler<2>::active_cell_iterator &cell_j,
      unsigned int                                        i0,
      unsigned int                                        j0)
    {
      Point<2>                  comm_p = cell_i->vertex(i0);
      std::vector<unsigned int> ind_i;
      std::vector<unsigned int> ind_j;
      for (unsigned int d = 0; d < 3; ++d)
        {
          if (i0 != d)
            ind_i.emplace(ind_i.begin(), d);
          if (j0 != d)
            ind_j.emplace_back(d);
        }
      Tensor<2, 2> Bi;
      Tensor<2, 2> Bj;
      Bi[0][0] = cell_i->vertex(ind_i[0])[0] - comm_p[0];
      Bi[1][0] = cell_i->vertex(ind_i[1])[0] - cell_i->vertex(ind_i[0])[0];
      Bi[0][1] = cell_i->vertex(ind_i[0])[1] - comm_p[1];
      Bi[1][1] = cell_i->vertex(ind_i[1])[1] - cell_i->vertex(ind_i[0])[1];

      Bj[0][0] = cell_j->vertex(ind_j[0])[0] - comm_p[0];
      Bj[1][0] = cell_j->vertex(ind_j[1])[0] - cell_j->vertex(ind_j[0])[0];
      Bj[0][1] = cell_j->vertex(ind_j[0])[1] - comm_p[1];
      Bj[1][1] = cell_j->vertex(ind_j[1])[1] - cell_j->vertex(ind_j[0])[1];

      for (unsigned int i = 0; i < i_cell.size(); ++i)
        {
          i_cell[i] = i_unit[i] * Bi + comm_p;
          j_cell[i] = j_unit[i] * Bj + comm_p;
        }
      return std::make_pair(Bi, Bj);
    }

    // Given a vector of unit_points in the reference triangle, this routine
    // computes the corresponding cell_points by the affine mapping for the
    // cell. It also returns the Jacobian of the affine mapping.
    Tensor<2, 2>
    compute_be_quad_point(
      std::vector<Point<2>>                              &unit_points,
      std::vector<Point<2>>                              &cell_points,
      const typename DoFHandler<2>::active_cell_iterator &cell,
      unsigned int                                        i0)
    {
      std::vector<Point<2>> vertices(3);
      for (unsigned int d = 0; d < 3; ++d)
        {
          vertices[d] = cell->vertex((i0 + d) % 3);
        }
      Tensor<2, 2> B;
      B[0][0] = vertices[1][0] - vertices[0][0];
      B[1][0] = vertices[2][0] - vertices[1][0];
      B[0][1] = vertices[1][1] - vertices[0][1];
      B[1][1] = vertices[2][1] - vertices[1][1];
      for (unsigned int i = 0; i < cell_points.size(); ++i)
        {
          cell_points[i] = unit_points[i] * B + vertices[0];
        }
      return B;
    }

    // This routine returns the tuple that contains the Jacobians of the affine
    // mapping to cell_i and cell_j as well as the point that is labeled as the
    // local index 0. These two affine mapping satisfy that the edge
    // (0,0)-->(1,0) maps to the common edge of the two cells.
    std::tuple<Tensor<2, 2>, Tensor<2, 2>, Point<2>>
    compute_be_quad_point_face(
      std::vector<Point<2>>                              &i_unit,
      std::vector<Point<2>>                              &j_unit,
      std::vector<Point<2>>                              &i_cell,
      std::vector<Point<2>>                              &j_cell,
      const typename DoFHandler<2>::active_cell_iterator &cell_i,
      const typename DoFHandler<2>::active_cell_iterator &cell_j,
      unsigned int                                        non_com_i,
      unsigned int                                        non_com_j)
    {
      std::vector<Point<2>> vertices;
      Point<2>              vi = cell_i->vertex(non_com_i);
      Point<2>              vj = cell_j->vertex(non_com_j);
      for (unsigned int d = 0; d < 3; ++d)
        {
          Point<2> diff = cell_i->vertex(non_com_i);
          diff -= cell_i->vertex(d);
          if (diff.norm() > 1e-12)
            vertices.emplace_back(cell_i->vertex(d));
        }

      Tensor<2, 2> Bi;
      Tensor<2, 2> Bj;

      Bi[0][0] = vertices[1][0] - vertices[0][0];
      Bi[1][0] = vi[0] - vertices[1][0];
      Bi[0][1] = vertices[1][1] - vertices[0][1];
      Bi[1][1] = vi[1] - vertices[1][1];

      Bj[0][0] = vertices[1][0] - vertices[0][0];
      Bj[1][0] = vj[0] - vertices[1][0];
      Bj[0][1] = vertices[1][1] - vertices[0][1];
      Bj[1][1] = vj[1] - vertices[1][1];

      for (unsigned int i = 0; i < i_unit.size(); ++i)
        {
          i_cell[i] = i_unit[i] * Bi + vertices[1];
          j_cell[i] = j_unit[i] * Bj + vertices[1];
        }
      return std::make_tuple(Bi, Bj, vertices[1]);
    }
  } // namespace



  template <int dim>
  void
  disjoint_cells_assembler(
    const typename DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename DoFHandler<dim>::active_cell_iterator &cell_j,
    CellAssemblingScratchData<dim>                       &scratch,
    PerTaskData<dim>                                     &task)
  {
    auto prm = scratch.prm;

    const double kappa_i = prm->kappa_value(cell_i->user_index(), cell_i->center());
    const double kappa_j = prm->kappa_value(cell_j->user_index(), cell_j->center());

    const unsigned int n_quad_i      = scratch.fev_i.get_quadrature().size();
    const unsigned int n_quad_j      = scratch.fev_j.get_quadrature().size();
    const unsigned int dofs_per_cell = scratch.fev_i.get_fe().dofs_per_cell;

    // initialize the task data including the DoF index for each vertex.
    task.local_matrix = 0;
    task.dof_indices.resize(6);
    task.active_dof_indices.resize(6);

    scratch.fev_i.reinit(cell_i);
    scratch.fev_j.reinit(cell_j);

    std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell);
    std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell);

    cell_i->get_dof_indices(local_dofs_i);
    cell_j->get_dof_indices(local_dofs_j);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      {
        task.dof_indices[i]                 = local_dofs_i[i];
        task.dof_indices[i + dofs_per_cell] = local_dofs_j[i];
      }

    // Here we can also initial active DoF indices for each vertex when
    // active_dof_index is available. Here active_dof_index is a new global DoF
    // index vector with size equal to the number of vertices satisfying that
    // when the vertex is defined on the boundary or the exterior domain, the
    // value is -1 (numbers::invalid_unsigned_int).

    // for (unsigned int i = 0; i < 6; ++i)
    //   task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];


    // Since for the two disjoint cells, the double integral is nonsingular.
    // Here we just apply the standard quadrature rule.
    const double pi2 = pow(M_PI, dim / 2.0);
    for (unsigned int qi = 0; qi < n_quad_i; ++qi)
      {
        const auto   quad_i = scratch.fev_i.quadrature_point(qi);
        const auto   JxW_i  = scratch.fev_i.JxW(qi);
        const double s_i =
          prm->fractional_power_value(cell_i->user_index(), quad_i);
        double abs_x = quad_i.norm();

        for (unsigned int qj = 0; qj < n_quad_j; ++qj)
          {
            const auto   quad_j = scratch.fev_j.quadrature_point(qj);
            const auto   JxW_j  = scratch.fev_j.JxW(qj);
            const double s_j =
              prm->fractional_power_value(cell_j->user_index(), quad_j);
            double abs_y        = quad_j.norm();
            double gamma_term   = gsl_sf_gamma((s_i + s_j) / 2.0);
            double bessel_order = (dim - s_i - s_j) / 2.0;
            double bessel_x =
              gsl_sf_bessel_Knu(bessel_order,
                                sqrt(kappa_i) * abs_x);
            double bessel_y =
              gsl_sf_bessel_Knu(bessel_order,
                                sqrt(kappa_j) * abs_y);
            double term = pow(2.0, 1. - (dim + s_i + s_j) / 2.0);
            double w_i =
              term / (pi2 * gamma_term) * pow(abs_y, s_i + s_j) * bessel_y;
            double w_j =
              term / (pi2 * gamma_term) * pow(abs_x, s_i + s_j) * bessel_x;

            const double kernel =
              sqrt(w_i * w_j) / pow(quad_j.distance(quad_i), dim + s_i + s_j);

            for (unsigned int k = 0; k < dofs_per_cell * 2; ++k)
              {
                const double phi_k_x =
                  (k < dofs_per_cell) ? scratch.fev_i.shape_value(k, qi) : 0;
                const double phi_k_y =
                  (k < dofs_per_cell) ?
                    0 :
                    scratch.fev_j.shape_value(k - dofs_per_cell, qj);
                for (unsigned int l = 0; l < dofs_per_cell * 2; ++l)
                  {
                    const double phi_l_x = (l < dofs_per_cell) ?
                                             scratch.fev_i.shape_value(l, qi) :
                                             0;
                    const double phi_l_y =
                      (l < dofs_per_cell) ?
                        0 :
                        scratch.fev_j.shape_value(l - dofs_per_cell, qj);

                    task.local_matrix(k, l) +=
                      ((phi_k_x - phi_k_y) * (phi_l_x - phi_l_y)) * kernel *
                      (JxW_i * JxW_j);
                  }
              }
          }
      }
  }


  template <int dim>
  void
  vertex_shared_cells_assembler(
    const typename DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename DoFHandler<dim>::active_cell_iterator &cell_j,
    VertexAssemblingScratchData<dim>                     &scratch,
    PerTaskData<dim>                                     &task)
  {
    auto         prm   = scratch.prm;
    const double s_max = prm->fractional_order_parameters.max_order;
    // const double s_min = prm->fractional_order_parameters.min_order;

    const double kappa_i = prm->kappa_value(cell_i->user_index(), cell_i->center());
    const double kappa_j = prm->kappa_value(cell_j->user_index(), cell_j->center());

    const unsigned int dofs_per_cell = dim + 1;
    const double       area_i        = cell_i->measure();
    const double       area_j        = cell_j->measure();
    const double       det           = 4 * area_i * area_j / (4. - 2. * s_max);

    // initialize the task data including the DoF index for each vertex.
    task.local_matrix = 0;
    task.dof_indices.resize(5);
    task.active_dof_indices.resize(5);

    std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell);
    std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell);

    cell_i->get_dof_indices(local_dofs_i);
    cell_j->get_dof_indices(local_dofs_j);

    AssertDimension(task.dof_indices.size(), 5);

    std::vector<unsigned int> ind_i;
    std::vector<unsigned int> ind_j;
    for (unsigned int d = 0; d < 3; ++d)
      {
        if (scratch.com_local_index_i != d)
          ind_i.emplace_back(d);
        if (scratch.com_local_index_j != d)
          ind_j.emplace_back(d);
      }
    task.dof_indices[0] = scratch.com_global_index;
    task.dof_indices[1] = local_dofs_i[ind_i[0]];
    task.dof_indices[2] = local_dofs_i[ind_i[1]];
    task.dof_indices[3] = local_dofs_j[ind_j[0]];
    task.dof_indices[4] = local_dofs_j[ind_j[1]];

    // for (unsigned int i = 0; i < 5; ++i)
    //   task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

    // Integration region is subdivided into two sub-regions and transferred
    // to the hypercube $(\xi,\eta_1,\eta_2,\eta_3) \in [0,1]^4$. We shall use
    // the tensor product Gaussian quadrature here.

    QGauss<3> quad_eta(7);
    QGauss<1> quad_xi(3);

    // The following i_unit_q and i_cell_q will only be used to compute the
    // distance in the dominator inside the kernel.

    std::vector<Point<2>> i_unit_q_1(quad_eta.size());
    std::vector<Point<2>> j_unit_q_1(quad_eta.size());
    std::vector<Point<2>> i_unit_q_2(quad_eta.size());
    std::vector<Point<2>> j_unit_q_2(quad_eta.size());

    std::vector<Point<2>> i_cell_q_1(quad_eta.size());
    std::vector<Point<2>> j_cell_q_1(quad_eta.size());
    std::vector<Point<2>> i_cell_q_2(quad_eta.size());
    std::vector<Point<2>> j_cell_q_2(quad_eta.size());

    BE_Vertex1 be1;
    BE_Vertex2 be2;

    const auto xi_q  = quad_xi.get_points();
    const auto eta_q = quad_eta.get_points();

    // Given $(1,\eta_1,\eta_2,\eta_3) \in [0,1]^4$, we first compute the
    // corresponding points in the reference triangle by the transformations.
    for (unsigned int q = 0; q < quad_eta.size(); ++q)
      {
        const auto unit_1_pair = be1.get_pair(eta_q[q]);
        const auto unit_2_pair = be2.get_pair(eta_q[q]);

        i_unit_q_1[q] = unit_1_pair.first;
        j_unit_q_1[q] = unit_1_pair.second;
        i_unit_q_2[q] = unit_2_pair.first;
        j_unit_q_2[q] = unit_2_pair.second;
      }

    // Then we compute the points in cell_i and cell_j.
    auto B = compute_be_quad_point_vertex(i_unit_q_1,
                                          j_unit_q_1,
                                          i_cell_q_1,
                                          j_cell_q_1,
                                          cell_i,
                                          cell_j,
                                          scratch.com_local_index_i,
                                          scratch.com_local_index_j);
    compute_be_quad_point_vertex(i_unit_q_2,
                                 j_unit_q_2,
                                 i_cell_q_2,
                                 j_cell_q_2,
                                 cell_i,
                                 cell_j,
                                 scratch.com_local_index_i,
                                 scratch.com_local_index_j);
    auto Bi = B.first;
    auto Bj = B.second;

    // Now we start to compute the local stiffness entries at quad points.
    const double pi2 = pow(M_PI, dim / 2.0);
    for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
      for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
        {
          // get the quadrature points in cell_i and cell_j.
          const Point<dim> x_q_1(xi_q[qxi][0] * (i_unit_q_1[qeta] * Bi) +
                                 cell_i->vertex(scratch.com_local_index_i));
          const Point<dim> y_q_1(xi_q[qxi][0] * (j_unit_q_1[qeta] * Bj) +
                                 cell_j->vertex(scratch.com_local_index_j));
          // Compute the fractional power
          const double power_q_1 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_1) +
             prm->fractional_power_value(cell_j->user_index(), y_q_1)) /
            2.;
          double abs_x        = x_q_1.norm();
          double abs_y        = y_q_1.norm();
          double gamma_term   = gsl_sf_gamma(power_q_1);
          double bessel_order = dim / 2.0 - power_q_1;
          double bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          double bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          double term = pow(2.0, 1. - (dim / 2.0 + power_q_1));

          double w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_1) * bessel_y;
          double w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_1) * bessel_x;
          const double coe1 = sqrt(w_i * w_j);

          const double kernel1 =
            pow(xi_q[qxi][0], (s_max - power_q_1) / (2 - s_max)) *
            eta_q[qeta][1] /
            pow(i_cell_q_1[qeta].distance(j_cell_q_1[qeta]),
                dim + 2. * power_q_1) *
            coe1;

          std::vector<double> psi_q_k_1(be1.n());
          std::vector<double> psi_q_l_1(be1.n());
          be1.evaluate(eta_q[qeta], psi_q_k_1);
          be1.evaluate(eta_q[qeta], psi_q_l_1);

          for (unsigned int k = 0; k < be1.n(); ++k)
            for (unsigned int l = 0; l < be1.n(); ++l)
              task.local_matrix(k, l) += kernel1 * psi_q_k_1[k] * psi_q_l_1[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;

          //----------------------------------------------------------------
          const Point<dim> x_q_2(xi_q[qxi][0] * (i_unit_q_2[qeta] * Bi) +
                                 cell_i->vertex(scratch.com_local_index_i));
          const Point<dim> y_q_2(xi_q[qxi][0] * (j_unit_q_2[qeta] * Bj) +
                                 cell_j->vertex(scratch.com_local_index_j));
          const double     power_q_2 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_2) +
             prm->fractional_power_value(cell_j->user_index(), y_q_2)) /
            2.;
          abs_x        = x_q_2.norm();
          abs_y        = y_q_2.norm();
          gamma_term   = gsl_sf_gamma(power_q_2);
          bessel_order = dim / 2.0 - power_q_2;
          bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          term = pow(2.0, 1. - (dim / 2.0 + power_q_2));

          w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_2) * bessel_y;
          w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_2) * bessel_x;
          const double coe2 = sqrt(w_i * w_j);

          const double kernel2 =
            pow(xi_q[qxi][0], (s_max - power_q_2) / (2 - s_max)) *
            eta_q[qeta][1] /
            pow(i_cell_q_2[qeta].distance(j_cell_q_2[qeta]),
                dim + 2. * power_q_2) *
            coe2;

          std::vector<double> psi_q_k_2(be2.n());
          std::vector<double> psi_q_l_2(be2.n());
          be2.evaluate(eta_q[qeta], psi_q_k_2);
          be2.evaluate(eta_q[qeta], psi_q_l_2);

          for (unsigned int k = 0; k < be2.n(); ++k)
            for (unsigned int l = 0; l < be2.n(); ++l)
              task.local_matrix(k, l) += kernel2 * psi_q_k_2[k] * psi_q_l_2[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
        }
  }


  template <int dim>
  void
  edge_shared_cells_assembler(
    const typename DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename DoFHandler<dim>::active_cell_iterator &cell_j,
    FaceAssemblingScratchData<dim>                       &scratch,
    PerTaskData<dim>                                     &task)
  {
    auto         prm   = scratch.prm;
    const double s_max = prm->fractional_order_parameters.max_order;
    // const double s_min = prm->fractional_order_parameters.min_order;

    const double kappa_i = prm->kappa_value(cell_i->user_index(), cell_i->center());
    const double kappa_j = prm->kappa_value(cell_j->user_index(), cell_j->center());

    // initialize the task data including the DoF index for each vertex.
    const unsigned int dofs_per_cell = dim + 1;
    const double       area_i        = cell_i->measure();
    const double       area_j        = cell_j->measure();
    const double       det           = 4 * area_i * area_j / (4. - 2. * s_max);

    task.local_matrix = 0;
    task.dof_indices.resize(4);
    task.active_dof_indices.resize(4);

    std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell);
    std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell);

    cell_i->get_dof_indices(local_dofs_i);
    cell_j->get_dof_indices(local_dofs_j);

    AssertDimension(task.dof_indices.size(), 4);

    task.dof_indices[0] = scratch.com_global_index.first;
    task.dof_indices[1] = scratch.com_global_index.second;
    task.dof_indices[2] = local_dofs_i[scratch.non_com_local_index_i];
    task.dof_indices[3] = local_dofs_j[scratch.non_com_local_index_j];
    // for (unsigned int i = 0; i < 4; ++i)
    //   task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

    // The computation follows from the vertex sharing case. Now there five
    // sub-regions.
    QGauss<3> quad_eta(7);
    QGauss<1> quad_xi(3);

    std::vector<Point<2>> i_unit_q_1(quad_eta.size());
    std::vector<Point<2>> j_unit_q_1(quad_eta.size());
    std::vector<Point<2>> i_unit_q_2(quad_eta.size());
    std::vector<Point<2>> j_unit_q_2(quad_eta.size());
    std::vector<Point<2>> i_unit_q_3(quad_eta.size());
    std::vector<Point<2>> j_unit_q_3(quad_eta.size());
    std::vector<Point<2>> i_unit_q_4(quad_eta.size());
    std::vector<Point<2>> j_unit_q_4(quad_eta.size());
    std::vector<Point<2>> i_unit_q_5(quad_eta.size());
    std::vector<Point<2>> j_unit_q_5(quad_eta.size());

    std::vector<Point<2>> i_cell_q_1(quad_eta.size());
    std::vector<Point<2>> j_cell_q_1(quad_eta.size());
    std::vector<Point<2>> i_cell_q_2(quad_eta.size());
    std::vector<Point<2>> j_cell_q_2(quad_eta.size());
    std::vector<Point<2>> i_cell_q_3(quad_eta.size());
    std::vector<Point<2>> j_cell_q_3(quad_eta.size());
    std::vector<Point<2>> i_cell_q_4(quad_eta.size());
    std::vector<Point<2>> j_cell_q_4(quad_eta.size());
    std::vector<Point<2>> i_cell_q_5(quad_eta.size());
    std::vector<Point<2>> j_cell_q_5(quad_eta.size());

    BE_Edge1 be1;
    BE_Edge2 be2;
    BE_Edge3 be3;
    BE_Edge4 be4;
    BE_Edge5 be5;

    const auto xi_q  = quad_xi.get_points();
    const auto eta_q = quad_eta.get_points();

    for (unsigned int q = 0; q < quad_eta.size(); ++q)
      {
        const auto unit_1_pair = be1.get_pair(eta_q[q]);
        const auto unit_2_pair = be2.get_pair(eta_q[q]);
        const auto unit_3_pair = be3.get_pair(eta_q[q]);
        const auto unit_4_pair = be4.get_pair(eta_q[q]);
        const auto unit_5_pair = be5.get_pair(eta_q[q]);

        i_unit_q_1[q] = unit_1_pair.first;
        j_unit_q_1[q] = unit_1_pair.second;
        i_unit_q_2[q] = unit_2_pair.first;
        j_unit_q_2[q] = unit_2_pair.second;
        i_unit_q_3[q] = unit_3_pair.first;
        j_unit_q_3[q] = unit_3_pair.second;
        i_unit_q_4[q] = unit_4_pair.first;
        j_unit_q_4[q] = unit_4_pair.second;
        i_unit_q_5[q] = unit_5_pair.first;
        j_unit_q_5[q] = unit_5_pair.second;
      }

    auto B = compute_be_quad_point_face(i_unit_q_1,
                                        j_unit_q_1,
                                        i_cell_q_1,
                                        j_cell_q_1,
                                        cell_i,
                                        cell_j,
                                        scratch.non_com_local_index_i,
                                        scratch.non_com_local_index_j);
    compute_be_quad_point_face(i_unit_q_2,
                               j_unit_q_2,
                               i_cell_q_2,
                               j_cell_q_2,
                               cell_i,
                               cell_j,
                               scratch.non_com_local_index_i,
                               scratch.non_com_local_index_j);
    compute_be_quad_point_face(i_unit_q_3,
                               j_unit_q_3,
                               i_cell_q_3,
                               j_cell_q_3,
                               cell_i,
                               cell_j,
                               scratch.non_com_local_index_i,
                               scratch.non_com_local_index_j);
    compute_be_quad_point_face(i_unit_q_4,
                               j_unit_q_4,
                               i_cell_q_4,
                               j_cell_q_4,
                               cell_i,
                               cell_j,
                               scratch.non_com_local_index_i,
                               scratch.non_com_local_index_j);
    compute_be_quad_point_face(i_unit_q_5,
                               j_unit_q_5,
                               i_cell_q_5,
                               j_cell_q_5,
                               cell_i,
                               cell_j,
                               scratch.non_com_local_index_i,
                               scratch.non_com_local_index_j);
    auto Bi = std::get<0>(B);
    auto Bj = std::get<1>(B);
    auto v  = std::get<2>(B);

    // todo: optimize by switch the loop order
    const double pi2 = pow(M_PI, dim / 2.);
    for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
      for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
        {
          const Point<dim> x_q_1(xi_q[qxi][0] * (i_unit_q_1[qeta] * Bi) + v);
          const Point<dim> y_q_1(xi_q[qxi][0] * (j_unit_q_1[qeta] * Bj) + v);
          const double     power_q_1 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_1) +
             prm->fractional_power_value(cell_j->user_index(), y_q_1)) /
            2.;
          double abs_x        = x_q_1.norm();
          double abs_y        = y_q_1.norm();
          double gamma_term   = gsl_sf_gamma(power_q_1);
          double bessel_order = dim / 2.0 - power_q_1;
          double bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          double bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          double term = pow(2.0, 1. - (dim / 2.0 + power_q_1));

          double w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_1) * bessel_y;
          double w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_1) * bessel_x;
          const double coe1 = sqrt(w_i * w_j);

          std::vector<double> psi_q_1(be1.n());
          const double        jacobian_q_1 = be1.evaluate(eta_q[qeta], psi_q_1);

          const double kernel1 =
            pow(xi_q[qxi][0], (s_max - power_q_1) / (2 - s_max)) *
            jacobian_q_1 /
            pow(i_cell_q_1[qeta].distance(j_cell_q_1[qeta]),
                dim + 2. * power_q_1) *
            coe1;

          for (unsigned int k = 0; k < be1.n(); ++k)
            for (unsigned int l = 0; l < be1.n(); ++l)
              task.local_matrix(k, l) += kernel1 * psi_q_1[k] * psi_q_1[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
          //----------------------------------------------------------------
          const Point<dim> x_q_2(xi_q[qxi][0] * (i_unit_q_2[qeta] * Bi) + v);
          const Point<dim> y_q_2(xi_q[qxi][0] * (j_unit_q_2[qeta] * Bj) + v);
          const double     power_q_2 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_2) +
             prm->fractional_power_value(cell_j->user_index(), y_q_2)) /
            2.;
          abs_x        = x_q_2.norm();
          abs_y        = y_q_2.norm();
          gamma_term   = gsl_sf_gamma(power_q_2);
          bessel_order = dim / 2.0 - power_q_2;
          bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          term = pow(2.0, 1. - (dim / 2.0 + power_q_2));

          w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_2) * bessel_y;
          w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_2) * bessel_x;
          const double coe2 = sqrt(w_i * w_j);

          std::vector<double> psi_q_2(be2.n());
          const double        jacobian_q_2 = be2.evaluate(eta_q[qeta], psi_q_2);

          const double kernel2 =
            pow(xi_q[qxi][0], (s_max - power_q_2) / (2 - s_max)) *
            jacobian_q_2 /
            pow(i_cell_q_2[qeta].distance(j_cell_q_2[qeta]),
                2. + 2. * power_q_2) *
            coe2;

          for (unsigned int k = 0; k < be2.n(); ++k)
            for (unsigned int l = 0; l < be2.n(); ++l)
              task.local_matrix(k, l) += kernel2 * psi_q_2[k] * psi_q_2[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
          //----------------------------------------------------------------
          const Point<dim> x_q_3(xi_q[qxi][0] * (i_unit_q_3[qeta] * Bi) + v);
          const Point<dim> y_q_3(xi_q[qxi][0] * (j_unit_q_3[qeta] * Bj) + v);
          const double     power_q_3 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_3) +
             prm->fractional_power_value(cell_j->user_index(), y_q_3)) /
            2.;
          abs_x        = x_q_3.norm();
          abs_y        = y_q_3.norm();
          gamma_term   = gsl_sf_gamma(power_q_3);
          bessel_order = dim / 2.0 - power_q_3;
          bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          term = pow(2.0, 1. - (dim / 2.0 + power_q_3));

          w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_3) * bessel_y;
          w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_3) * bessel_x;
          const double coe3 = sqrt(w_i * w_j);

          std::vector<double> psi_q_3(be3.n());
          const double        jacobian_q_3 = be3.evaluate(eta_q[qeta], psi_q_3);

          const double kernel3 =
            pow(xi_q[qxi][0], (s_max - power_q_3) / (2 - s_max)) *
            jacobian_q_3 /
            pow(i_cell_q_3[qeta].distance(j_cell_q_3[qeta]),
                dim + 2. * power_q_3) *
            coe3;

          for (unsigned int k = 0; k < be3.n(); ++k)
            for (unsigned int l = 0; l < be3.n(); ++l)
              task.local_matrix(k, l) += kernel3 * psi_q_3[k] * psi_q_3[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
          //----------------------------------------------------------------
          const Point<dim> x_q_4(xi_q[qxi][0] * (i_unit_q_4[qeta] * Bi) + v);
          const Point<dim> y_q_4(xi_q[qxi][0] * (j_unit_q_4[qeta] * Bj) + v);
          const double     power_q_4 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_4) +
             prm->fractional_power_value(cell_j->user_index(), y_q_4)) /
            2.;
          abs_x        = x_q_4.norm();
          abs_y        = y_q_4.norm();
          gamma_term   = gsl_sf_gamma(power_q_4);
          bessel_order = dim / 2.0 - power_q_4;
          bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          term = pow(2.0, 1. - (dim / 2.0 + power_q_4));

          w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_4) * bessel_y;
          w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_4) * bessel_x;
          const double coe4 = sqrt(w_i * w_j);

          std::vector<double> psi_q_4(be4.n());
          const double        jacobian_q_4 = be4.evaluate(eta_q[qeta], psi_q_4);

          const double kernel4 =
            pow(xi_q[qxi][0], (s_max - power_q_4) / (2 - s_max)) *
            jacobian_q_4 /
            pow(i_cell_q_4[qeta].distance(j_cell_q_4[qeta]),
                dim + 2. * power_q_4) *
            coe4;

          for (unsigned int k = 0; k < be4.n(); ++k)
            for (unsigned int l = 0; l < be4.n(); ++l)
              task.local_matrix(k, l) += kernel4 * psi_q_4[k] * psi_q_4[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
          //----------------------------------------------------------------
          const Point<dim> x_q_5(xi_q[qxi][0] * (i_unit_q_5[qeta] * Bi) + v);
          const Point<dim> y_q_5(xi_q[qxi][0] * (j_unit_q_5[qeta] * Bj) + v);
          const double     power_q_5 =
            (prm->fractional_power_value(cell_i->user_index(), x_q_5) +
             prm->fractional_power_value(cell_j->user_index(), y_q_5)) /
            2.;
          abs_x        = x_q_5.norm();
          abs_y        = y_q_5.norm();
          gamma_term   = gsl_sf_gamma(power_q_5);
          bessel_order = dim / 2.0 - power_q_5;
          bessel_x =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_i) * abs_x);
          bessel_y =
            gsl_sf_bessel_Knu(bessel_order, sqrt(kappa_j) * abs_y);
          term = pow(2.0, 1. - (dim / 2.0 + power_q_5));

          w_i =
            term / (pi2 * gamma_term) * pow(abs_y, 2.0 * power_q_5) * bessel_y;
          w_j =
            term / (pi2 * gamma_term) * pow(abs_x, 2.0 * power_q_5) * bessel_x;
          const double coe5 = sqrt(w_i * w_j);

          std::vector<double> psi_q_5(be5.n());
          const double        jacobian_q_5 = be5.evaluate(eta_q[qeta], psi_q_5);

          const double kernel5 =
            pow(xi_q[qxi][0], (s_max - power_q_5) / (2 - s_max)) *
            jacobian_q_5 /
            pow(i_cell_q_5[qeta].distance(j_cell_q_5[qeta]),
                dim + 2. * power_q_5) *
            coe5;

          for (unsigned int k = 0; k < be5.n(); ++k)
            for (unsigned int l = 0; l < be5.n(); ++l)
              task.local_matrix(k, l) += kernel5 * psi_q_5[k] * psi_q_5[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
        }
  }

  template <int dim>
  void
  cell_shared_cells_assembler(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    CellAssemblingScratchData<dim>                       &scratch,
    PerTaskData<dim>                                     &task)
  {
    auto         prm   = scratch.prm;
    const double s_max = prm->fractional_order_parameters.max_order;
    // const double s_min = prm->fractional_order_parameters.min_order;

    // initialize the task data including the DoF index for each vertex.
    task.local_matrix = 0;
    task.dof_indices.resize(3);
    task.active_dof_indices.resize(3);

    if (cell->material_id() == 1)
      return;

    // const double powers = prm->fractional_power.value(cell->center());

    const unsigned int dofs_per_cell = dim + 1;
    const double       area          = cell->measure();
    const double       det =
      4 * area * area / ((4. - 2. * s_max) * (2. - 2. * s_max));

    std::vector<types::global_dof_index> local_dofs(dofs_per_cell);

    AssertDimension(task.dof_indices.size(), 3);
    cell->get_dof_indices(task.dof_indices);
    // for (unsigned int i = 0; i < 3; ++i)
    //   task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

    // Compute the transformed integral in three sub-regions.
    QGauss<3> quad_eta(9);
    QGauss<1> quad_xi(3);

    // points for \eta
    std::vector<Point<2>> unit_q_1(quad_eta.size());
    std::vector<Point<2>> unit_q_2(quad_eta.size());
    std::vector<Point<2>> unit_q_3(quad_eta.size());

    // (1,\eta) --> reference points for cell_i
    std::vector<Point<2>> unit_q_1_x(quad_eta.size());
    std::vector<Point<2>> unit_q_2_x(quad_eta.size());
    std::vector<Point<2>> unit_q_3_x(quad_eta.size());

    // (1,\eta) --> reference points for cell_j
    std::vector<Point<2>> unit_q_1_y(quad_eta.size());
    std::vector<Point<2>> unit_q_2_y(quad_eta.size());
    std::vector<Point<2>> unit_q_3_y(quad_eta.size());

    // reference points for cell_i -> cell_i points
    std::vector<Point<2>> cell_q_1_x(quad_eta.size());
    std::vector<Point<2>> cell_q_2_x(quad_eta.size());
    std::vector<Point<2>> cell_q_3_x(quad_eta.size());

    // reference points for cell_j -> cell_j points
    std::vector<Point<2>> cell_q_1_y(quad_eta.size());
    std::vector<Point<2>> cell_q_2_y(quad_eta.size());
    std::vector<Point<2>> cell_q_3_y(quad_eta.size());

    BE_Cell1 be1;
    BE_Cell2 be2;
    BE_Cell3 be3;

    const auto xi_q  = quad_xi.get_points();
    const auto eta_q = quad_eta.get_points();

    for (unsigned int q = 0; q < quad_eta.size(); ++q)
      {
        unit_q_1[q] = be1.get_point(eta_q[q]);
        unit_q_2[q] = be2.get_point(eta_q[q]);
        unit_q_3[q] = be3.get_point(eta_q[q]);

        const auto unit_1_pair_x = be1.get_pair_x(eta_q[q]);
        const auto unit_2_pair_x = be2.get_pair_x(eta_q[q]);
        const auto unit_3_pair_x = be3.get_pair_x(eta_q[q]);

        unit_q_1_x[q] = unit_1_pair_x.first;
        unit_q_2_x[q] = unit_2_pair_x.first;
        unit_q_3_x[q] = unit_3_pair_x.first;

        const auto unit_1_pair_y = be1.get_pair_y(eta_q[q]);
        const auto unit_2_pair_y = be2.get_pair_y(eta_q[q]);
        const auto unit_3_pair_y = be3.get_pair_y(eta_q[q]);

        unit_q_1_y[q] = unit_1_pair_y.first;
        unit_q_2_y[q] = unit_2_pair_y.first;
        unit_q_3_y[q] = unit_3_pair_y.first;
      }

    auto B = compute_be_quad_point(unit_q_1_x, cell_q_1_x, cell, 0);
    compute_be_quad_point(unit_q_2_x, cell_q_2_x, cell, 0);
    compute_be_quad_point(unit_q_3_x, cell_q_3_x, cell, 0);

    compute_be_quad_point(unit_q_1_y, cell_q_1_y, cell, 0);
    compute_be_quad_point(unit_q_2_y, cell_q_2_y, cell, 0);
    compute_be_quad_point(unit_q_3_y, cell_q_3_y, cell, 0);

    for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
      for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
        {
          // quadrature points in cell_i and cell_j
          const Point<dim> x_q_1(xi_q[qxi][0] * (unit_q_1_x[qeta] * B) +
                                 cell->vertex(0));
          const Point<dim> y_q_1(xi_q[qxi][0] * (unit_q_1_y[qeta] * B) +
                                 cell->vertex(0));
          const double     power_q_1 = (prm->fractional_power_value(cell->user_index(), x_q_1) +
                                    prm->fractional_power_value(cell->user_index(), y_q_1)) /
                                   2.;
          const double coe1 =
            prm->coefficient.value(x_q_1) *
            sqrt(prm->diffusion.value(x_q_1) * prm->diffusion.value(y_q_1));

          std::vector<double> psi_q_1(be1.n());
          const double        jacobian_q_1 = be1.evaluate(eta_q[qeta], psi_q_1);

          const double kernel1 =
            (coe1 * jacobian_q_1 *
             pow(xi_q[qxi][0], (s_max - power_q_1) / (2 - s_max)) *
             pow(eta_q[qeta][0], 2. - 2. * power_q_1) *
             pow(eta_q[qeta][1], (s_max - power_q_1) / (1 - s_max))) /
            pow((unit_q_1[qeta] * B).norm(), 2. + 2. * power_q_1);

          for (unsigned int k = 0; k < be1.n(); ++k)
            for (unsigned int l = 0; l < be1.n(); ++l)
              task.local_matrix(k, l) += kernel1 * psi_q_1[k] * psi_q_1[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;

          // ----------------------------------------------------------------
          const Point<dim> x_q_2((xi_q[qxi][0] * unit_q_2_x[qeta]) * B +
                                 cell->vertex(0));
          const Point<dim> y_q_2((xi_q[qxi][0] * unit_q_2_y[qeta]) * B +
                                 cell->vertex(0));
          const double     power_q_2 = (prm->fractional_power_value(cell->user_index(), x_q_2) +
                                    prm->fractional_power_value(cell->user_index(), y_q_2)) /
                                   2.;
          const double coe2 =
            prm->coefficient.value(x_q_2) *
            sqrt(prm->diffusion.value(x_q_2) * prm->diffusion.value(y_q_2));

          std::vector<double> psi_q_2(be2.n());
          const double        jacobian_q_2 = be2.evaluate(eta_q[qeta], psi_q_2);

          const double kernel2 =
            (coe2 * jacobian_q_2 *
             pow(xi_q[qxi][0], (s_max - power_q_2) / (2 - s_max)) *
             pow(eta_q[qeta][0], 2. - 2. * power_q_2) *
             pow(eta_q[qeta][1], (s_max - power_q_2) / (1 - s_max))) /
            pow((unit_q_2[qeta] * B).norm(), 2. + 2. * power_q_2);

          for (unsigned int k = 0; k < be2.n(); ++k)
            for (unsigned int l = 0; l < be2.n(); ++l)
              task.local_matrix(k, l) += kernel2 * psi_q_2[k] * psi_q_2[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
          //----------------------------------------------------------------
          const Point<dim> x_q_3((xi_q[qxi][0] * unit_q_3_x[qeta]) * B +
                                 cell->vertex(0));
          const Point<dim> y_q_3((xi_q[qxi][0] * unit_q_3_y[qeta]) * B +
                                 cell->vertex(0));
          const double     power_q_3 = (prm->fractional_power_value(cell->user_index(), x_q_3) +
                                    prm->fractional_power_value(cell->user_index(), y_q_3)) /
                                   2.;
          const double coe3 =
            prm->coefficient.value(x_q_3) *
            sqrt(prm->diffusion.value(x_q_3) * prm->diffusion.value(y_q_3));

          std::vector<double> psi_q_3(be3.n());
          const double        jacobian_q_3 = be3.evaluate(eta_q[qeta], psi_q_3);

          const double kernel3 =
            (coe3 * jacobian_q_3 *
             pow(xi_q[qxi][0], (s_max - power_q_3) / (2 - s_max)) *
             pow(eta_q[qeta][0], 2. - 2. * power_q_3) *
             pow(eta_q[qeta][1], (s_max - power_q_3) / (1 - s_max))) /
            pow((unit_q_3[qeta] * B).norm(), 2. + 2. * power_q_3);

          for (unsigned int k = 0; k < be3.n(); ++k)
            for (unsigned int l = 0; l < be3.n(); ++l)
              task.local_matrix(k, l) += kernel3 * psi_q_3[k] * psi_q_3[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
        }
  }

  // Only works for constant fractional power
  // as well as radius equal to 1.
  template <int dim>
  void
  complement_cells_assembler(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    ComplementAssemblingScratchData<dim>                 &scratch,
    PerTaskData<dim>                                     &task)
  {
    auto prm = scratch.prm;

    const unsigned int n_quad_x      = scratch.fev.get_quadrature().size();
    const unsigned int dofs_per_cell = scratch.fev.get_fe().dofs_per_cell;
    const double       domain_size = prm->triangulation_parameters.domain_size;
    const double       radius_square = domain_size * domain_size;

    // initialize the task data including the DoF index for each vertex.
    task.local_matrix = 0;

    scratch.fev.reinit(cell);
    AssertDimension(task.dof_indices.size(), 3);
    cell->get_dof_indices(task.dof_indices);
    // for (unsigned int i = 0; i < 3; ++i)
    //   task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

    QGauss<1>             quad_theta(9);
    std::vector<Point<1>> q_theta(quad_theta.size());
    for (unsigned int q = 0; q < quad_theta.size(); ++q)
      q_theta[q][0] = 2. * numbers::PI * quad_theta.point(q)[0];

    const double power =
      prm->fractional_power_value(cell->user_index(), Point<dim>());
    const double kappa = prm->kappa_value(cell->user_index(), Point<dim>());

    const double coe = 0.5 * std::pow(2.0, 1. - dim / 2. + power) *
                       std::pow(kappa, dim / 2 + power) /
                       std::pow(numbers::PI, dim / 2) /
                       std::fabs(gsl_sf_gamma(-power));

    // const double coe = pow(2.0, 2 * power - 1) * gsl_sf_gamma(dim / 2 +
    // power) /
    //                    pow(numbers::PI, dim / 2) /
    //                    std::fabs(gsl_sf_gamma(-power));
    for (unsigned int qx = 0; qx < n_quad_x; ++qx)
      {
        const auto q_x = scratch.fev.quadrature_point(qx);
        const auto JxW = scratch.fev.JxW(qx);
        double     psi = 0;
        for (unsigned int qtheta = 0; qtheta < quad_theta.size(); ++qtheta)
          {
            const double polar_sum = q_x[0] * cos(q_theta[qtheta][0]) +
                                     q_x[1] * sin(q_theta[qtheta][0]);
            const double rho =
              sqrt(polar_sum * polar_sum + radius_square - q_x.square()) -
              polar_sum;

            psi += coe / kappa * gsl_sf_bessel_Knu(power, kappa * rho) *
                   pow(rho, -power) * quad_theta.weight(qtheta) * 2 *
                   numbers::PI;

            // psi += coe / (pow(rho, 2. * power) * (2 * power)) *
            //        quad_theta.weight(qtheta) * 2 * numbers::PI;
          }
        for (unsigned int k = 0; k < dofs_per_cell; ++k)
          for (unsigned int l = 0; l < dofs_per_cell; ++l)
            {
              task.local_matrix(k, l) += psi * scratch.fev.shape_value(k, qx) *
                                         scratch.fev.shape_value(l, qx) * JxW;
            }
      }
  }

  template <int dim>
  void
  kernel_depended_identical_patch_assembler(
    const DesingularizedVariableKernel<dim>                      &kernel,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    CellAssemblingScratchData<dim>                               &scratch,
    PerTaskData<dim>                                             &task)
  {
    auto       prm        = scratch.prm;
    const auto user_index = cell->user_index();
    // Order of the graded substitutions: the global maximum, or (local mode)
    // the largest order on this cell, which removes the residual powers of
    // the transformed integrand for a cell with constant order.
    double s_max = prm->fractional_order_parameters.max_order;
    if (prm->local_duffy_order)
      {
        s_max = prm->fractional_power_value(user_index, cell->center());
        for (unsigned int v = 0; v < 3; ++v)
          s_max = std::max(s_max, prm->fractional_power_value(user_index, cell->vertex(v)));
        s_max = std::min(s_max, 1.0 - 1e-9);
      }
    // const double s_min = prm->fractional_order_parameters.min_order;

    // initialize the task data including the DoF index for each vertex.
    task.local_matrix = 0;
    task.dof_indices.resize(3);
    task.active_dof_indices.resize(3);


    if (cell->material_id() == 1)
      return;

    // const double powers = prm->fractional_power.value(cell->center());

    const unsigned int dofs_per_cell = dim + 1;
    const double       area          = cell->measure();
    const double       det =
      4 * area * area / ((4. - 2. * s_max) * (2. - 2. * s_max));

    std::vector<types::global_dof_index> local_dofs(dofs_per_cell);

    AssertDimension(task.dof_indices.size(), 3);
    cell->get_dof_indices(task.dof_indices);
    // for (unsigned int i = 0; i < 3; ++i)
    //   task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

    // Compute the transformed integral in three sub-regions.
    QGauss<3> quad_eta(prm->quadrature_rules.near_field_degree_for_eta);
    QGauss<1> quad_xi(prm->quadrature_rules.near_field_degree_for_xi);

    // points for \eta
    std::vector<Point<2>> unit_q_1(quad_eta.size());
    std::vector<Point<2>> unit_q_2(quad_eta.size());
    std::vector<Point<2>> unit_q_3(quad_eta.size());

    // (1,\eta) --> reference points for cell_i
    std::vector<Point<2>> unit_q_1_x(quad_eta.size());
    std::vector<Point<2>> unit_q_2_x(quad_eta.size());
    std::vector<Point<2>> unit_q_3_x(quad_eta.size());

    // (1,\eta) --> reference points for cell_j
    std::vector<Point<2>> unit_q_1_y(quad_eta.size());
    std::vector<Point<2>> unit_q_2_y(quad_eta.size());
    std::vector<Point<2>> unit_q_3_y(quad_eta.size());

    // reference points for cell_i -> cell_i points
    std::vector<Point<2>> cell_q_1_x(quad_eta.size());
    std::vector<Point<2>> cell_q_2_x(quad_eta.size());
    std::vector<Point<2>> cell_q_3_x(quad_eta.size());

    // reference points for cell_j -> cell_j points
    std::vector<Point<2>> cell_q_1_y(quad_eta.size());
    std::vector<Point<2>> cell_q_2_y(quad_eta.size());
    std::vector<Point<2>> cell_q_3_y(quad_eta.size());

    BE_Cell1 be1;
    BE_Cell2 be2;
    BE_Cell3 be3;

    const auto xi_q  = quad_xi.get_points();
    const auto eta_q = quad_eta.get_points();

    for (unsigned int q = 0; q < quad_eta.size(); ++q)
      {
        unit_q_1[q] = be1.get_point(eta_q[q]);
        unit_q_2[q] = be2.get_point(eta_q[q]);
        unit_q_3[q] = be3.get_point(eta_q[q]);

        const auto unit_1_pair_x = be1.get_pair_x(eta_q[q]);
        const auto unit_2_pair_x = be2.get_pair_x(eta_q[q]);
        const auto unit_3_pair_x = be3.get_pair_x(eta_q[q]);

        unit_q_1_x[q] = unit_1_pair_x.first;
        unit_q_2_x[q] = unit_2_pair_x.first;
        unit_q_3_x[q] = unit_3_pair_x.first;

        const auto unit_1_pair_y = be1.get_pair_y(eta_q[q]);
        const auto unit_2_pair_y = be2.get_pair_y(eta_q[q]);
        const auto unit_3_pair_y = be3.get_pair_y(eta_q[q]);

        unit_q_1_y[q] = unit_1_pair_y.first;
        unit_q_2_y[q] = unit_2_pair_y.first;
        unit_q_3_y[q] = unit_3_pair_y.first;
      }

    auto B = compute_be_quad_point(unit_q_1_x, cell_q_1_x, cell, 0);
    compute_be_quad_point(unit_q_2_x, cell_q_2_x, cell, 0);
    compute_be_quad_point(unit_q_3_x, cell_q_3_x, cell, 0);

    compute_be_quad_point(unit_q_1_y, cell_q_1_y, cell, 0);
    compute_be_quad_point(unit_q_2_y, cell_q_2_y, cell, 0);
    compute_be_quad_point(unit_q_3_y, cell_q_3_y, cell, 0);

    for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
      for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
        {
          // quadrature points in cell_i and cell_j
          const Point<dim> x_q_1(xi_q[qxi][0] * (unit_q_1_x[qeta] * B) +
                                 cell->vertex(0));
          const Point<dim> y_q_1(xi_q[qxi][0] * (unit_q_1_y[qeta] * B) +
                                 cell->vertex(0));
          const double     power_q_1 = (prm->fractional_power_value(user_index, x_q_1) +
                                    prm->fractional_power_value(user_index, y_q_1)) /
                                   2.;
          const double coe1 =
            kernel.kernel_value(x_q_1, y_q_1, user_index, user_index);

          std::vector<double> psi_q_1(be1.n());
          const double        jacobian_q_1 = be1.evaluate(eta_q[qeta], psi_q_1);

          const double kernel1 =
            (coe1 * jacobian_q_1 *
             pow(xi_q[qxi][0], (s_max - power_q_1) / (2 - s_max)) *
             pow(eta_q[qeta][0], 2. - 2. * power_q_1) *
             pow(eta_q[qeta][1], (s_max - power_q_1) / (1 - s_max))) /
            pow((unit_q_1[qeta] * B).norm(), 2. + 2. * power_q_1);

          for (unsigned int k = 0; k < be1.n(); ++k)
            for (unsigned int l = 0; l < be1.n(); ++l)
              task.local_matrix(k, l) += kernel1 * psi_q_1[k] * psi_q_1[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;

          // ----------------------------------------------------------------
          const Point<dim> x_q_2((xi_q[qxi][0] * unit_q_2_x[qeta]) * B +
                                 cell->vertex(0));
          const Point<dim> y_q_2((xi_q[qxi][0] * unit_q_2_y[qeta]) * B +
                                 cell->vertex(0));
          const double     power_q_2 = (prm->fractional_power_value(user_index, x_q_2) +
                                    prm->fractional_power_value(user_index, y_q_2)) /
                                   2.;
          const double coe2 =
            kernel.kernel_value(x_q_2, y_q_2, user_index, user_index);

          std::vector<double> psi_q_2(be2.n());
          const double        jacobian_q_2 = be2.evaluate(eta_q[qeta], psi_q_2);

          const double kernel2 =
            (coe2 * jacobian_q_2 *
             pow(xi_q[qxi][0], (s_max - power_q_2) / (2 - s_max)) *
             pow(eta_q[qeta][0], 2. - 2. * power_q_2) *
             pow(eta_q[qeta][1], (s_max - power_q_2) / (1 - s_max))) /
            pow((unit_q_2[qeta] * B).norm(), 2. + 2. * power_q_2);

          for (unsigned int k = 0; k < be2.n(); ++k)
            for (unsigned int l = 0; l < be2.n(); ++l)
              task.local_matrix(k, l) += kernel2 * psi_q_2[k] * psi_q_2[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
          //----------------------------------------------------------------
          const Point<dim> x_q_3((xi_q[qxi][0] * unit_q_3_x[qeta]) * B +
                                 cell->vertex(0));
          const Point<dim> y_q_3((xi_q[qxi][0] * unit_q_3_y[qeta]) * B +
                                 cell->vertex(0));
          const double     power_q_3 = (prm->fractional_power_value(user_index, x_q_3) +
                                    prm->fractional_power_value(user_index, y_q_3)) /
                                   2.;
          const double coe3 =
            kernel.kernel_value(x_q_3, y_q_3, user_index, user_index);

          std::vector<double> psi_q_3(be3.n());
          const double        jacobian_q_3 = be3.evaluate(eta_q[qeta], psi_q_3);

          const double kernel3 =
            (coe3 * jacobian_q_3 *
             pow(xi_q[qxi][0], (s_max - power_q_3) / (2 - s_max)) *
             pow(eta_q[qeta][0], 2. - 2. * power_q_3) *
             pow(eta_q[qeta][1], (s_max - power_q_3) / (1 - s_max))) /
            pow((unit_q_3[qeta] * B).norm(), 2. + 2. * power_q_3);

          for (unsigned int k = 0; k < be3.n(); ++k)
            for (unsigned int l = 0; l < be3.n(); ++l)
              task.local_matrix(k, l) += kernel3 * psi_q_3[k] * psi_q_3[l] *
                                         quad_xi.weight(qxi) *
                                         quad_eta.weight(qeta) * det;
        }
  }

  template void
  disjoint_cells_assembler(
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    CellAssemblingScratchData<2> &,
    PerTaskData<2> &);

  template void
  vertex_shared_cells_assembler(
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    VertexAssemblingScratchData<2> &,
    PerTaskData<2> &);

  template void
  edge_shared_cells_assembler(
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    FaceAssemblingScratchData<2> &,
    PerTaskData<2> &);

  template void
  cell_shared_cells_assembler(
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    CellAssemblingScratchData<2> &,
    PerTaskData<2> &);

  template void
  complement_cells_assembler(
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    ComplementAssemblingScratchData<2> &,
    PerTaskData<2> &);

  template void
  kernel_depended_identical_patch_assembler(
    const DesingularizedVariableKernel<2> &,
    const typename dealii::DoFHandler<2>::active_cell_iterator &,
    CellAssemblingScratchData<2> &,
    PerTaskData<2> &);
} // namespace FDAssembler