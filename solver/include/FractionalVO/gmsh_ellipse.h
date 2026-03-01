#pragma once

#include <deal.II/grid/tria.h>

#include "FractionalVO/parameter.h"

namespace ProblemEllipse
{
  template <int dim>
  void
  get_gmsh_grid(std::shared_ptr<EllipticProblemParameters<dim>> prm);

  void
  get_gmsh_disk(std::shared_ptr<TestParameters<2>> prm);

  void
  get_gmsh_flowery(std::shared_ptr<TestParameters<2>> prm);

  // template <int dim>
  // void
  // read_gmsh_grid(std::shared_ptr<TestParameters<dim>> prm,
  //                dealii::Triangulation<dim>          &triangulation);

  // template <int dim>
  // void
  // create_problem_grid(std::shared_ptr<TestParameters<dim>> prm,
  //                     dealii::Triangulation<dim>          &triangulation);
} // namespace ProblemEllipse