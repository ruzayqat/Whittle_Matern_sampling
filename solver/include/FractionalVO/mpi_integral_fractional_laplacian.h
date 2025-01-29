#pragma once

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/generic_linear_algebra.h>

#include <h2opus/distributed/distributed_hmatrix.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/local_assembler.h"
#include "FractionalVO/parameter.h"

template <int dim>
class MPIFDProblem
{
public:
  MPIFDProblem(const std::shared_ptr<TestParameters<dim>> prm);

  void
  run();

  unsigned int
  get_n_global_dofs()
  {
    return dof_handler.n_dofs();
  }

  dealii::DoFHandler<dim> &
  get_dof_handler()
  {
    return dof_handler;
  }

  dealii::MappingFE<dim, dim>
  get_fe_mapping()
  {
    return mapping;
  }

  void
  vmult(dealii::TrilinosWrappers::MPI::Vector &dst,
        dealii::TrilinosWrappers::MPI::Vector &src) const;

protected:
  void
  make_grid();

  void
  setup_system();

  void
  compute_rhs();

  void
  assemble_system();

  void
  solve();

  void
  output_results() const;

  std::shared_ptr<TestParameters<dim>> prm;

  const MPI_Comm             mpi_communicator;
  dealii::ConditionalOStream pcout;

protected:
  dealii::parallel::fullydistributed::Triangulation<dim> triangulation;
  dealii::FE_SimplexP<dim>                               fe;
  dealii::QWitherdenVincentSimplex<dim>                  quadrature_formula;

  dealii::DoFHandler<dim>     dof_handler;
  dealii::MappingFE<dim, dim> mapping;

  dealii::IndexSet locally_owned_dofs;
  dealii::IndexSet locally_relevant_dofs;

  dealii::AffineConstraints<double>         near_field_constraints;
  dealii::TrilinosWrappers::SparsityPattern near_field_sp;
  dealii::TrilinosWrappers::SparseMatrix    near_field_matrix;

  dealii::TrilinosWrappers::MPI::Vector solution;
  dealii::TrilinosWrappers::MPI::Vector rhs;

  std::vector<std::set<typename dealii::DoFHandler<dim>::active_cell_iterator>>
    vertex_to_cell_dof_map;

  std::vector<unsigned int> vertex_to_dof_map;
  std::vector<int>          inverse_index_map;
  std::vector<int>          index_map;

  dealii::Triangulation<dim> serial_triangulation;
  dealii::DoFHandler<dim>    serial_dof_handler;
  DistributedHMatrix         hmatrix;

  dealii::AffineConstraints<double>         far_field_constraints;
  dealii::TrilinosWrappers::SparsityPattern far_field_sp;
  dealii::TrilinosWrappers::SparseMatrix    far_field_matrix;

  dealii::TrilinosWrappers::SparseMatrix complement_matrix;

  std::vector<unsigned int> serial_parallel_cell_index_map;
  std::vector<unsigned int> serial_cell_subdomain_ids;

protected:
  void
  near_field_assemble_system_one_cell(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    FDAssembler::CellAssemblingScratchData<dim>                  &scratch,
    FDAssembler::PerTaskData<dim>                                &task);

  void
  assemble_complement();

  void
  near_field_copy_local_to_global(const FDAssembler::PerTaskData<dim> &task);

  std::vector<double>
  mpi_compute_density_values();
};