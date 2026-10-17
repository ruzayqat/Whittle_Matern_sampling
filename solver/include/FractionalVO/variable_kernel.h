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

private:
  const std::shared_ptr<TestParameters<dim>> prm;
  VariableKernelFD<dim>                      kernel;
  bool                                       exclude_attached_cells = true;
};