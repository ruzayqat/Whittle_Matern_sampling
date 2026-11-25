#include "FractionalVO/variable_kernel.h"

#include <deal.II/base/point.h>

#include "FractionalVO/dealii_utilities.h"

// for computing Gamma and modified Bessel function of second type
#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>

#include <cmath>


using namespace dealii;

namespace
{
  template <int dim>
  double
  average_power(const std::shared_ptr<TestParameters<dim>> &prm,
                const Point<dim>                           &px,
                const Point<dim>                           &py,
                unsigned int                                user_index_x,
                unsigned int                                user_index_y)
  {
    return (prm->fractional_power_value(user_index_x, px) +
            prm->fractional_power_value(user_index_y, py)) /
           2.0;
  }

  template <int dim>
  double
  average_kappa(const std::shared_ptr<TestParameters<dim>> &prm,
                const Point<dim>                           &px,
                const Point<dim>                           &py,
                unsigned int                                user_index_x,
                unsigned int                                user_index_y)
  {
    return (prm->kappa_value(user_index_x, px) +
            prm->kappa_value(user_index_y, py)) /
           2.0;
  }

  template <int dim>
  double
  kernel_prefactor(const double power, const double kappa)
  {
    return 0.5 * std::pow(2.0, 1. - dim / 2. + power) *
           std::pow(kappa, dim / 2. + power) / std::pow(numbers::PI, dim / 2.) /
           std::fabs(gsl_sf_gamma(-power));
  }
} // namespace

double
besselk_modified(double nu, double z)
{
  constexpr double tol_small = 1e-4;
  constexpr double tol_large = 5e4;

  if (z == 0.0)
    return std::numeric_limits<double>::infinity();

  if (z <= tol_small)
    {
      return std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) * std::pow(z, -nu);
    }

  if (z >= tol_large)
    {
      return std::sqrt(numbers::PI / (2.0 * z)) * std::exp(-z);
    }

  return gsl_sf_bessel_Knu(nu, z);
}

template <int dim>
VariableKernelFD<dim>::VariableKernelFD(
  const std::shared_ptr<TestParameters<dim>> prm)
  : prm(prm)
{}


template <int dim>
double
VariableKernelFD<dim>::kernel_value(const Point<dim> &px,
                                    const Point<dim> &py,
                                    unsigned int      user_index_x,
                                    unsigned int      user_index_y) const
{
  const Tensor<1, dim> R = px - py;
  if (prm->fast_kernel && user_index_x < 16 && user_index_y < 16)
    return prm->fast_kernel(R.norm(), user_index_x, user_index_y);
  const double power = average_power(prm, px, py, user_index_x, user_index_y);

  const double kappa = average_kappa(prm, px, py, user_index_x, user_index_y);
  const double coe   = kernel_prefactor<dim>(power, kappa);

  return coe * besselk_modified(dim / 2. + power, kappa * R.norm()) /
         std::pow(R.norm(), dim / 2. + power);

  // const double coe = pow(2.0, 2 * power - 1) * gsl_sf_gamma(dim / 2 + power)
  // /
  //                    pow(numbers::PI, dim / 2) /
  //                    std::fabs(gsl_sf_gamma(-power));
  // return coe / std::pow(R.norm(), dim + 2 * power);
}


template <int dim>
DesingularizedVariableKernel<dim>::DesingularizedVariableKernel(
  const std::shared_ptr<TestParameters<dim>> prm)
  : prm(prm)
{}


template <int dim>
double
DesingularizedVariableKernel<dim>::kernel_value(const Point<dim> &px,
                                                const Point<dim> &py,
                                                unsigned int      user_index_x,
                                                unsigned int user_index_y) const
{
  constexpr double tol_small = 1e-4;

  const Tensor<1, dim> R        = px - py;
  const double         distance = R.norm();
  if (prm->fast_desingularized_kernel && user_index_x < 16 && user_index_y < 16)
    return prm->fast_desingularized_kernel(distance, user_index_x, user_index_y);
  const double power = average_power(prm, px, py, user_index_x, user_index_y);
  const double kappa = average_kappa(prm, px, py, user_index_x, user_index_y);
  const double nu    = dim / 2. + power;
  const double coe   = kernel_prefactor<dim>(power, kappa);

  if (distance == 0.0)
    {
      return coe * std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) *
             std::pow(kappa, -nu);
    }

  const double z = kappa * distance;
  if (z <= tol_small)
    {
      return coe * std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) *
             std::pow(kappa, -nu);
    }

  return coe * besselk_modified(nu, z) * std::pow(distance, nu);
}


// TODO: try to precompute the values on these quadrature points
template <int dim>
VariableFD<dim>::VariableFD(const DoFHandler<dim>                     &dh,
                            const dealii::Quadrature<dim>             &quad,
                            const std::shared_ptr<TestParameters<dim>> prm)
  : H2OpusWrappers::KernelFEM<dim>(dh)
  , prm(prm)
  , mapping(dh.get_fe())
  , quad(quad)
  , kernel(prm)
{
  unsigned int n_quad_points =
    dh.get_triangulation().n_active_cells() * quad.size();
  quad_points.resize(n_quad_points);
  quad_weights.reinit(n_quad_points);

  FEValues<dim> fev(dh.get_fe(),
                    quad,
                    update_quadrature_points | update_JxW_values);
  for (const auto &cell : dh.active_cell_iterators())
    {
      fev.reinit(cell);
      unsigned int index_start = cell->global_active_cell_index() * quad.size();
      for (unsigned int q = 0; q < quad.size(); ++q)
        {
          quad_points[index_start + q]  = fev.quadrature_point(q);
          quad_weights[index_start + q] = fev.JxW(q);
        }
    }
}

template <int dim>
double
VariableFD<dim>::operator()(double *x, double *y) const
{
  Point<dim> px, py;
  for (unsigned int d = 0; d < dim; ++d)
    {
      px[d] = x[d];
      py[d] = y[d];
    }
  const double dist_px_py = px.distance(py);

  if (dist_px_py != 0)
    {
      return kernel.kernel_value(px, py);
    }
  else
    {
      return 0;
    }
}


template <int dim>
double
VariableFD<dim>::region_kernel(const double      *x,
                               const double      *y,
                               const unsigned int a,
                               const unsigned int b) const
{
  Point<dim> px, py;
  for (unsigned int d = 0; d < dim; ++d)
    {
      px[d] = x[d];
      py[d] = y[d];
    }
  return px.distance(py) != 0 ? kernel.kernel_value(px, py, a, b) : 0;
}


template <int dim>
double
VariableQuadFD<dim>::region_kernel(const double      *x,
                                   const double      *y,
                                   const unsigned int a,
                                   const unsigned int b) const
{
  Point<dim> px, py;
  for (unsigned int d = 0; d < dim; ++d)
    {
      px[d] = x[d];
      py[d] = y[d];
    }
  return px.distance(py) != 0 ? kernel.kernel_value(px, py, a, b) : 0;
}


template <int dim>
double
VariableFD<dim>::operator()(int ind_x, int ind_y) const
{
  // Now we compute the double integral on the corresponding two
  // patches.
  unsigned int q_size = quad.size();

  auto &fe         = this->dh.get_fe();
  auto  px_patches = this->vertex_to_cell_map[ind_x];
  auto  py_patches = this->vertex_to_cell_map[ind_y];

  double res = 0;

  for (const auto &cell_x : px_patches)
    if (cell_x->material_id() != 1)
      {
        for (const auto &cell_y : py_patches)
          if (cell_y->material_id() != 1)
            {
              if (GridTools::is_two_cells_attached<dim>(cell_x, cell_y) ==
                  false)
                {
                  const unsigned int local_ind_x =
                    GridTools::get_local_index<dim>(cell_x, ind_x);
                  const unsigned int local_ind_y =
                    GridTools::get_local_index<dim>(cell_y, ind_y);

                  for (unsigned int qx = 0; qx < q_size; ++qx)
                    {
                      unsigned int qx_index =
                        cell_x->global_active_cell_index() * q_size + qx;

                      const double u_x =
                        fe.shape_value(local_ind_x, quad.point(qx));
                      const auto   q_x   = quad_points[qx_index];
                      const double JxW_x = quad_weights[qx_index];

                      for (unsigned int qy = 0; qy < q_size; ++qy)
                        {
                          unsigned int qy_index =
                            cell_y->global_active_cell_index() * q_size + qy;

                          const double u_y =
                            fe.shape_value(local_ind_y, quad.point(qy));
                          const auto   q_y   = quad_points[qy_index];
                          const double JxW_y = quad_weights[qy_index];

                          const double kernel_value =
                            kernel.kernel_value(q_x,
                                                q_y,
                                                cell_x->user_index(),
                                                cell_y->user_index());

                          res += kernel_value * u_x * u_y * JxW_x * JxW_y;
                        }
                    }
                }
            }
      }
  return res;
}


template <int dim>
VariableQuadFD<dim>::VariableQuadFD(
  const std::shared_ptr<TestParameters<dim>> prm)
  : prm(prm)
  , kernel(prm)
{}

template <int dim>
double
VariableQuadFD<dim>::operator()(double *x, double *y) const
{
  Point<dim> px, py;
  for (unsigned int d = 0; d < dim; ++d)
    {
      px[d] = x[d];
      py[d] = y[d];
    }
  const double dist_px_py = px.distance(py);

  if (dist_px_py != 0)
    {
      return kernel.kernel_value(px, py);
    }
  else
    {
      return 0;
    }
}


template <int dim>
double
VariableQuadFD<dim>::operator()(
  const Point<dim>                                        &px,
  const typename Triangulation<dim>::active_cell_iterator &cell_x,
  const Point<dim>                                        &py,
  const typename Triangulation<dim>::active_cell_iterator &cell_y) const
{
  if (!exclude_attached_cells)
    {
      // plain kernel, consistent with the interpolated admissible blocks
      const double dist_px_py = px.distance(py);
      return dist_px_py != 0 ? kernel.kernel_value(px,
                                                   py,
                                                   cell_x->user_index(),
                                                   cell_y->user_index()) :
                               0;
    }
  if (GridTools::is_two_cells_attached<dim>(cell_x, cell_y) == false)
    {
      const double dist_px_py = px.distance(py);

      if (dist_px_py != 0)
        {
          return kernel.kernel_value(px,
                                     py,
                                     cell_x->user_index(),
                                     cell_y->user_index());
        }
      else
        {
          Assert(false,
                 ExcMessage("We are about to compute on the singular point."));
          return 0;
        }
    }
  return 0;
}

template class VariableKernelFD<2>;
template class VariableKernelFD<3>;
template class DesingularizedVariableKernel<2>;
template class DesingularizedVariableKernel<3>;
template class VariableFD<2>;
template class VariableFD<3>;
template class VariableQuadFD<2>;
template class VariableQuadFD<3>;