#include "FractionalVO/variable_kernel.h"

#include <deal.II/base/point.h>

#include "FractionalVO/dealii_utilities.h"


// for computing Gamma and modified Bessel function of second type
#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>

using namespace dealii;


// TODO: try to precompute the values on these quadrature points
template <int dim>
VariableFD<dim>::VariableFD(const DoFHandler<dim>                     &dh,
                            const dealii::Quadrature<dim>             &quad,
                            const std::shared_ptr<TestParameters<dim>> prm)
  : H2OpusWrappers::KernelFEM<dim>(dh)
  , prm(prm)
  , mapping(dh.get_fe())
  , quad(quad)
{
  unsigned int n_quad_points =
    dh.get_triangulation().n_active_cells() * quad.size();
  quad_points.resize(n_quad_points);
  quad_weights.reinit(n_quad_points);
  diff_values.reinit(n_quad_points);
  power_values.reinit(n_quad_points);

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
          diff_values[index_start + q] =
            prm->diffusion.value(quad_points[index_start + q]);
          power_values[index_start + q] =
            prm->fractional_power.value(quad_points[index_start + q]);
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
      const double power =
        (prm->fractional_power.value(px) + prm->fractional_power.value(py)) /
        2.0;
      const double pi2 = pow(M_PI, dim/2.);
      double abs_x = px.norm();
      double abs_y = py.norm();
      double gamma_term = gsl_sf_gamma(power);
      double bessel_order = dim/2. - power;
      double bessel_x = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_x);
      double bessel_y = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_y);
      double term = pow(2.0, 1. - (dim/2. + power));
      double w_i =  term / (pi2 * gamma_term) *
                   pow(abs_y, 2. * power) * bessel_y;
      double w_j = term / (pi2 * gamma_term) *
                   pow(abs_x, 2. * power) * bessel_x;

      const double coe = sqrt(w_i * w_j);
      return coe / pow(dist_px_py, dim + 2.0 * power);
    }
  else
    {
      return 0;
    }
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

  double       res = 0;
  const double pi2 = pow(M_PI, dim/2.);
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
                      const auto   q_x     = quad_points[qx_index];
                      const double power_x = power_values[qx_index];
                      const double JxW_x   = quad_weights[qx_index];
                      double abs_x = q_x.norm();

                      for (unsigned int qy = 0; qy < q_size; ++qy)
                        {
                          unsigned int qy_index =
                            cell_y->global_active_cell_index() * q_size + qy;

                          const double u_y =
                            fe.shape_value(local_ind_y, quad.point(qy));
                          const auto   q_y     = quad_points[qy_index];
                          const double power_y = power_values[qy_index];
                          const double JxW_y   = quad_weights[qy_index];

                          
                          
                          double abs_y = q_y.norm();
                          double gamma_term = gsl_sf_gamma((power_x + power_y)/2.);
                          double bessel_order = dim/2. - (power_x + power_y)/2.;
                          double bessel_x = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_x);
                          double bessel_y = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_y);
                          double term = pow(2.0, 1. - (dim/2. + (power_x + power_y)/2.));
                          double w_i =  term / (pi2 * gamma_term) *
                                       pow(abs_y, power_x + power_y) * bessel_y;
                          double w_j = term / (pi2 * gamma_term) *
                                       pow(abs_x, power_x + power_y) * bessel_x;

                          const double coe = sqrt(w_i * w_j);
                          res +=
                            JxW_x * JxW_y * coe * u_x * u_y /
                            pow(q_x.distance(q_y), dim + power_x + power_y);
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
      const double power =
        (prm->fractional_power.value(px) + prm->fractional_power.value(py)) /
        2.0;
      const double pi2 = pow(M_PI, dim/2.);
      double abs_x = px.norm();
      double abs_y = py.norm();
      double gamma_term = gsl_sf_gamma(power);
      double bessel_order = dim/2. - power;
      double bessel_x = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_x);
      double bessel_y = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_y);
      double term = pow(2.0, 1. - (dim/2. + power));
      double w_i =  term / (pi2 * gamma_term) *
                   pow(abs_y, 2. * power) * bessel_y;
      double w_j = term / (pi2 * gamma_term) *
                   pow(abs_x, 2. * power) * bessel_x;

      const double coe = sqrt(w_i * w_j);
      return coe / pow(dist_px_py, dim + 2.0 * power);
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
  if (GridTools::is_two_cells_attached<dim>(cell_x, cell_y) == false)
    {
      const double dist_px_py = px.distance(py);

      if (dist_px_py != 0)
        {
          const double power = (prm->fractional_power.value(px) +
                                prm->fractional_power.value(py)) /
                               2.0;
          const double pi2 = pow(M_PI, dim/2.);
          double abs_x = px.norm();
          double abs_y = py.norm();
          double gamma_term = gsl_sf_gamma(power);
          double bessel_order = dim/2. - power;
          double bessel_x = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_x);
          double bessel_y = gsl_sf_bessel_Knu(bessel_order, sqrt(prm->constants.kappa) * abs_y);
          double term = pow(2.0, 1. - (dim/2. + power));
          double w_i =  term / (pi2 * gamma_term) *
                       pow(abs_y, 2. * power) * bessel_y;
          double w_j = term / (pi2 * gamma_term) *
                       pow(abs_x, 2. * power) * bessel_x;

          const double coe = sqrt(w_i * w_j);
          return coe / pow(dist_px_py, dim + 2.0 * power);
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

template class VariableFD<2>;
template class VariableFD<3>;
template class VariableQuadFD<2>;
template class VariableQuadFD<3>;