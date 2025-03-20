#pragma once

#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <h2opus.h>

#include "FractionalVO/h2opus_wrappers.h"
#include "FractionalVO/parameter.h"

template <int dim>
class VariableKernelFD
{
public:
  VariableKernelFD(const std::shared_ptr<TestParameters<dim>> prm);

  double
  kernel_value(const dealii::Point<dim> &px, const dealii::Point<dim> &py);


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
  dealii::Vector<double>                     diff_values;
  dealii::Vector<double>                     power_values;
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

private:
  const std::shared_ptr<TestParameters<dim>> prm;
};