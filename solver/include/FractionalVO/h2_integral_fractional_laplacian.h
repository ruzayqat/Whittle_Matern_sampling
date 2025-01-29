#pragma once
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/types.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <h2opus.h>

#include "FractionalVO/h2opus_wrappers.h"
#include "FractionalVO/local_assembler.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/variable_kernel.h"

template <int dim>
class FDProblem
{
public:
  FDProblem(const std::shared_ptr<TestParameters<dim>> prm);

  void
  run();

  dealii::SparseMatrix<double> &
  get_near_field_matrix()
  {
    return near_field_matrix;
  }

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

  unsigned int
  get_n_active_dofs()
  {
    return n_active_dofs;
  }

  std::vector<dealii::types::global_dof_index>
  get_active_dof_indices()
  {
    return active_dof_index;
  }

  dealii::MappingFE<dim>
  get_fe_mapping()
  {
    return mapping;
  }

  dealii::TimerOutput &
  get_timer()
  {
    return timer;
  }

  dealii::Vector<double> &
  get_rhs()
  {
    return rhs;
  }


  void
  vmult(dealii::Vector<double> &dst, const dealii::Vector<double> &src) const;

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

protected:
  dealii::Triangulation<dim>            triangulation;
  dealii::FE_SimplexP<dim>              fe;
  dealii::QWitherdenVincentSimplex<dim> quadrature_formula;

  dealii::DoFHandler<dim> dof_handler;
  dealii::MappingFE<dim>  mapping;

  dealii::AffineConstraints<double> near_field_constraints;
  dealii::SparsityPattern           near_field_sp;
  dealii::SparseMatrix<double>      near_field_matrix;

  dealii::AffineConstraints<double> far_field_constraints;
  dealii::SparsityPattern           far_field_sp;
  dealii::SparseMatrix<double>      far_field_matrix;

  H2OpusWrappers::HierarchicalMatrix<dim> far_field_coupling_matrix;

  dealii::Vector<double> solution;
  dealii::Vector<double> rhs;

  unsigned int                                 n_active_dofs;
  std::vector<dealii::types::global_dof_index> active_dof_index;
  std::vector<std::set<typename dealii::DoFHandler<dim>::active_cell_iterator>>
    vertex_to_cell_dof_map;

  dealii::TimerOutput timer;

private:
  void
  near_field_assemble_system_one_cell(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    FDAssembler::CellAssemblingScratchData<dim>                  &scratch,
    FDAssembler::PerTaskData<dim>                                &task);

  void
  near_field_copy_local_to_global(const FDAssembler::PerTaskData<dim> &task);

  void
  assemble_one_cell(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    FDAssembler::CellAssemblingScratchData<dim>                  &scratch,
    FDAssembler::PerTaskData<dim>                                &task);

  void
  dummy_copier(const FDAssembler::PerTaskData<dim> &){};

  friend class H2Tester;
};