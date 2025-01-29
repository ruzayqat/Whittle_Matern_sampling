#pragma once
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/types.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_pyramid_p.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_simplex_p_bubbles.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/tria.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include "FractionalVO/parameter.h"

class IntegralFractionalLaplacianTester;
class IntegralFractionalLaplacianVariableTester;

template <int dim>
class IntegralFractionalLaplacian
{
public:
  IntegralFractionalLaplacian(const std::shared_ptr<TestParameters<dim>> prm);
  void
  run();

  dealii::FullMatrix<double> &
  get_system_matrix()
  {
    return system_matrix;
  }

  std::vector<dealii::types::global_dof_index> &
  get_active_dof_indices()
  {
    return active_dof_index;
  }



  struct CellAssemblingScratchData;
  struct FaceAssemblingScratchData;
  struct VertexAssemblingScratchData;
  struct DomainAssemblingScratchData;
  struct ComplementAssemblingScratchData;
  struct PerTaskData;

protected:
  void
  make_grid();
  void
  make_volume_constrained_grid();
  void
  setup_system();
  void
  compute_rhs();
  void
  assemble_system();
  void
  assemble_complement();
  void
  solve();
  void
  output_results() const;

  std::shared_ptr<TestParameters<dim>> prm;

  dealii::Triangulation<dim, dim>       triangulation;
  unsigned int                          fe_degree;
  dealii::FE_SimplexP<dim>              fe;
  dealii::QWitherdenVincentSimplex<dim> quadrature_formula;

  dealii::DoFHandler<dim> dof_handler;
  dealii::MappingFE<dim>  mapping;

  dealii::FullMatrix<double>        system_matrix;
  dealii::AffineConstraints<double> constraints;

  dealii::Vector<double> solution;
  dealii::Vector<double> system_rhs;

  unsigned int                                 n_active_dofs;
  std::vector<dealii::types::global_dof_index> active_dof_index;
  std::vector<dealii::types::global_dof_index> dof_index;

  void
  disjoint_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    CellAssemblingScratchData                                    &scratch,
    PerTaskData                                                  &task);

  void
  vertex_shared_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    VertexAssemblingScratchData                                  &scratch,
    PerTaskData                                                  &task);

  void
  edge_shared_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    FaceAssemblingScratchData                                    &scratch,
    PerTaskData                                                  &task);


  void
  cell_shared_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    CellAssemblingScratchData                                    &scratch,
    PerTaskData                                                  &task);

  void
  complement_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    ComplementAssemblingScratchData                              &scratch,
    PerTaskData                                                  &task);

  void
  assemble_system_one_cell(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    CellAssemblingScratchData                                    &scratch,
    PerTaskData                                                  &task);

  void
  copy_local_to_global(const PerTaskData &task);

  void
  assemble_one_cell(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    CellAssemblingScratchData                                    &scratch,
    PerTaskData                                                  &task);

  void
  dummy_copier(const PerTaskData &){};

  void
  apply_zero_boundary_values();

  void
  apply_nonlocal_zero_boundary_values(const dealii::types::material_id id);

  dealii::Tensor<1, dim>
  get_power_gradient(const dealii::Point<dim> &p) const;

  friend class IntegralFractionalLaplacianTester;
  friend class IntegralFractionalLaplacianVariableTester;
};

template <int dim>
struct IntegralFractionalLaplacian<dim>::CellAssemblingScratchData
{
  dealii::FEValues<dim>                                         fev_i;
  dealii::FEValues<dim>                                         fev_j;
  const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i;

  CellAssemblingScratchData(
    const dealii::Mapping<dim>                                   &mapping,
    const dealii::FE_SimplexP<dim>                               &fe,
    const dealii::QSimplex<dim>                                  &quad,
    const dealii::UpdateFlags                                     flags,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i)
    : fev_i(mapping, fe, quad, flags)
    , fev_j(mapping, fe, quad, flags)
    , cell_i(cell_i)
  {}

  CellAssemblingScratchData(const CellAssemblingScratchData &sd)
    : fev_i(sd.fev_i.get_mapping(),
            sd.fev_i.get_fe(),
            sd.fev_i.get_quadrature(),
            sd.fev_i.get_update_flags())
    , fev_j(sd.fev_j.get_mapping(),
            sd.fev_j.get_fe(),
            sd.fev_j.get_quadrature(),
            sd.fev_j.get_update_flags())
    , cell_i(sd.cell_i)
  {}
};

template <int dim>
struct IntegralFractionalLaplacian<dim>::VertexAssemblingScratchData
{
  dealii::types::global_dof_index com_global_index;
  unsigned int                    com_local_index_i;
  unsigned int                    com_local_index_j;

  VertexAssemblingScratchData(
    const dealii::types::global_dof_index &com_global_index,
    const unsigned int                    &com_local_index_i,
    const unsigned int                    &com_local_index_j)
    : com_global_index(com_global_index)
    , com_local_index_i(com_local_index_i)
    , com_local_index_j(com_local_index_j)
  {}

  VertexAssemblingScratchData(const VertexAssemblingScratchData &sd)
    : com_global_index(sd.com_global_index)
    , com_local_index_i(sd.com_local_index_i)
    , com_local_index_j(sd.com_local_index_j)
  {}
};

template <int dim>
struct IntegralFractionalLaplacian<dim>::FaceAssemblingScratchData
{
  std::pair<dealii::types::global_dof_index, dealii::types::global_dof_index>
               com_global_index;
  unsigned int non_com_local_index_i;
  unsigned int non_com_local_index_j;

  FaceAssemblingScratchData(
    std::pair<dealii::types::global_dof_index, dealii::types::global_dof_index>
                 &com_global_index,
    unsigned int &non_com_local_index_i,
    unsigned int &non_com_local_index_j)
    : com_global_index(com_global_index)
    , non_com_local_index_i(non_com_local_index_i)
    , non_com_local_index_j(non_com_local_index_j)
  {}

  FaceAssemblingScratchData(const FaceAssemblingScratchData &sd)
    : com_global_index(sd.com_global_index)
    , non_com_local_index_i(sd.non_com_local_index_i)
    , non_com_local_index_j(sd.non_com_local_index_j)
  {}
};
template <int dim>
struct IntegralFractionalLaplacian<dim>::ComplementAssemblingScratchData
{
  dealii::FEValues<dim> fev;
  ComplementAssemblingScratchData(const dealii::Mapping<dim>     &mapping,
                                  const dealii::FE_SimplexP<dim> &fe,
                                  const dealii::QSimplex<dim>    &quad,
                                  const dealii::UpdateFlags       flags)
    : fev(mapping, fe, quad, flags)
  {}

  ComplementAssemblingScratchData(const ComplementAssemblingScratchData &sd)
    : fev(sd.fev.get_mapping(),
          sd.fev.get_fe(),
          sd.fev.get_quadrature(),
          sd.fev.get_update_flags())
  {}
};

template <int dim>
struct IntegralFractionalLaplacian<dim>::PerTaskData
{
  dealii::FullMatrix<double>                   local_matrix;
  std::vector<dealii::types::global_dof_index> dof_indices;
  std::vector<dealii::types::global_dof_index> active_dof_indices;

  PerTaskData(const unsigned n_dofs)
    : local_matrix(n_dofs, n_dofs)
    , dof_indices(n_dofs)
    , active_dof_indices(n_dofs)
  {}
};
