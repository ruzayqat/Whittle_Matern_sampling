#pragma once

#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <h2opus.h>

#include <limits>

#include "FractionalVO/h2opus_wrappers.h"
#include "FractionalVO/parameter.h"

double
besselk_modified(double nu, double z);

template <int dim>
class VariableKernelFD
{
public:
  VariableKernelFD(const std::shared_ptr<TestParameters<dim>> prm);

  double
  kernel_value(
    const dealii::Point<dim> &px,
    const dealii::Point<dim> &py,
    unsigned int user_index_x = std::numeric_limits<unsigned int>::max(),
    unsigned int user_index_y = std::numeric_limits<unsigned int>::max()) const;


private:
  const std::shared_ptr<TestParameters<dim>> prm;
};

template <int dim>
class DesingularizedVariableKernel
{
public:
  DesingularizedVariableKernel(const std::shared_ptr<TestParameters<dim>> prm);

  double
  kernel_value(
    const dealii::Point<dim> &px,
    const dealii::Point<dim> &py,
    unsigned int user_index_x = std::numeric_limits<unsigned int>::max(),
    unsigned int user_index_y = std::numeric_limits<unsigned int>::max()) const;


private:
  const std::shared_ptr<TestParameters<dim>> prm;
};

template <int dim>
class VariableFD : public H2OpusWrappers::KernelFEM<dim>
{
public:
  VariableFD(const dealii::DoFHandler<dim>             &dh,
             const dealii::Quadrature<dim>             &quad,
             const std::shared_ptr<TestParameters<dim>> prm);

  virtual double
  operator()(double *pt_x, double *pt_y) const override;

  virtual double
  operator()(int ind_x, int ind_y) const override;

  dealii::Quadrature<dim> &
  get_quadrature()
  {
    return quad;
  }

  const std::shared_ptr<TestParameters<dim>>
  get_parameter()
  {
    return prm;
  }

  // Kernel of the region pair (user indices a, b) at two points; 0 at r = 0.
  // Used for the coupling matrices of region-aware admissible blocks.
  double
  region_kernel(const double      *x,
                const double      *y,
                const unsigned int a,
                const unsigned int b) const;

  // Kernel between two points of cells with user indices a and b.
  double
  point_kernel(const dealii::Point<dim> &px,
               const dealii::Point<dim> &py,
               const unsigned int        a,
               const unsigned int        b) const
  {
    return kernel.kernel_value(px, py, a, b);
  }

  // Batched kernel of the user-index pair (a, b) from squared distances
  // r2 > 0 (TestParameters::fast_kernel_r2); false if none is configured.
  bool
  region_kernel_r2(const double     *r2,
                   double           *out,
                   const std::size_t n,
                   const unsigned int a,
                   const unsigned int b) const
  {
    if (!prm->fast_kernel_r2 || a >= 16 || b >= 16)
      return false;
    prm->fast_kernel_r2(r2, out, n, a, b);
    return true;
  }

  // Quadrature point and weight number q of the active cell with global
  // active index c are entries c * quad.size() + q.
  const dealii::Point<dim> &
  quadrature_point(const unsigned int index) const
  {
    return quad_points[index];
  }

  double
  quadrature_weight(const unsigned int index) const
  {
    return quad_weights[index];
  }

  // P1 shape function of local vertex a at quadrature point q.
  double
  shape_value(const unsigned int a, const unsigned int q) const
  {
    return this->dh.get_fe().shape_value(a, quad.point(q));
  }

private:
  const std::shared_ptr<TestParameters<dim>> prm;
  dealii::MappingFE<dim>                     mapping;
  dealii::Quadrature<dim>                    quad;
  std::vector<dealii::Point<dim>>            quad_points;
  dealii::Vector<double>                     quad_weights;

  VariableKernelFD<dim> kernel;
};


template <int dim>
class VariableQuadFD
{
public:
  VariableQuadFD(const std::shared_ptr<TestParameters<dim>> prm);

  virtual double
  operator()(double *pt_x, double *pt_y) const;

  virtual double
  operator()(
    const dealii::Point<dim>                                        &px,
    const typename dealii::Triangulation<dim>::active_cell_iterator &cell_x,
    const dealii::Point<dim>                                        &py,
    const typename dealii::Triangulation<dim>::active_cell_iterator &cell_y)
    const;

  // When true (default), pairs of quadrature points in attached cells (cells
  // sharing a vertex) return 0 in the cell-aware evaluation. The H-matrix can
  // only honour this in its dense blocks, since admissible blocks interpolate
  // the plain kernel, so mpi_compute_density_values() sets it to false and
  // removes the attached pairs exactly after the H-matrix product.
  void
  set_exclude_attached_cells(const bool exclude)
  {
    exclude_attached_cells = exclude;
  }

  // Kernel of the region pair (user indices a, b) at two points; 0 at r = 0.
  double
  region_kernel(const double      *x,
                const double      *y,
                const unsigned int a,
                const unsigned int b) const;

  // Batched kernel of the user-index pair (a, b) from squared distances
  // r2 > 0 (TestParameters::fast_kernel_r2); false if none is configured.
  bool
  region_kernel_r2(const double     *r2,
                   double           *out,
                   const std::size_t n,
                   const unsigned int a,
                   const unsigned int b) const
  {
    if (!prm->fast_kernel_r2 || a >= 16 || b >= 16)
      return false;
    prm->fast_kernel_r2(r2, out, n, a, b);
    return true;
  }

  bool
  get_exclude_attached_cells() const
  {
    return exclude_attached_cells;
  }

private:
  const std::shared_ptr<TestParameters<dim>> prm;
  VariableKernelFD<dim>                      kernel;
  bool                                       exclude_attached_cells = true;
};