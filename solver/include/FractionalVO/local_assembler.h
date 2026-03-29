// ---------------------------------------------------------------------
// Local assembling routines for the fractional kernel in the two
// dimensional space. Here we only consider the integrals defined on two
// triangles and shape functions are linear. Variable-order of the
// fractional kernel is also considered in this code.
//
// The algorithm is based on the Galerkin boundary element methods. For
// derivation of the transformation as well as the approximation analysis,
// please see Chapter 5 of the book
//
// Boundary Element Methods, Stefan A. Sauter and Christoph Schwab, 2010
//
// For the algorithm in application to the integral fractional Laplacian,
// please see
//
// A short FE implementation for a 2d homogeneous Dirichlet problem of a
// fractional Laplacian, G Acosta, FM Bersetche, JP Borthagaray,
// Computers & Mathematics with Applications, 74(4), 874--816.
//
// For the algorithm for the variable-order fractional or general nonlocal
// kernel, please see
//
// Finite element discretizations for variable-order fractional diffusion
// problems, Wenyu Lei, George Turkiyyah, Omar Knio, in preparation.
//
// Wenyu Lei
// Jan 5, 2023
// ---------------------------------------------------------------------

#pragma once

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/types.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include "FractionalVO/parameter.h"
#include "FractionalVO/variable_kernel.h"

namespace FDAssembler
{
  /**
   * @brief Essential data for the local stiffness matrix when two cells
   * cell_i and cell_j are disjoint.
   *
   * @param fev_i, fev_j include essential finite element informations
   * in cell_i and cell_j, respectively. They should be initialized with
   * dealii::Mapping<dim> for linear elements, dealii::FiniteElement<dim>,
   * dealii::Quadrature<dim>, and dealii::UpdateFlags.
   * @param cell_i cell iterator for cell_i
   * @param prm parameter class that includes the functions for the diffusion
   * coefficient as well as the variable-order function.
   */
  template <int dim>
  struct CellAssemblingScratchData
  {
    dealii::FEValues<dim>                                         fev_i;
    dealii::FEValues<dim>                                         fev_j;
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i;
    std::shared_ptr<TestParameters<dim>>                          prm;

    CellAssemblingScratchData(
      const std::shared_ptr<TestParameters<dim>>                    prm,
      const dealii::Mapping<dim>                                   &mapping,
      const dealii::FE_SimplexP<dim>                               &fe,
      const dealii::QSimplex<dim>                                  &quad,
      const dealii::UpdateFlags                                     flags,
      const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i)
      : fev_i(mapping, fe, quad, flags)
      , fev_j(mapping, fe, quad, flags)
      , cell_i(cell_i)
      , prm(prm)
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
      , prm(sd.prm)
    {}
  };

  /**
   * @brief Essential data for the local stiffness matrix when two cells
   * cell_i and cell_j share only one vertex.
   *
   * @param com_global_index gives the global DoF index of the sharing vertex.
   * @param com_local_index_i, com_local_index_j are the local vertex index of
   * the sharing vertex at cell_i and cell_j, respectively.
   */
  template <int dim>
  struct VertexAssemblingScratchData
  {
    dealii::types::global_dof_index      com_global_index;
    unsigned int                         com_local_index_i;
    unsigned int                         com_local_index_j;
    std::shared_ptr<TestParameters<dim>> prm;

    VertexAssemblingScratchData(
      const std::shared_ptr<TestParameters<dim>> prm,
      const dealii::types::global_dof_index     &com_global_index,
      const unsigned int                        &com_local_index_i,
      const unsigned int                        &com_local_index_j)
      : com_global_index(com_global_index)
      , com_local_index_i(com_local_index_i)
      , com_local_index_j(com_local_index_j)
      , prm(prm)
    {}

    VertexAssemblingScratchData(const VertexAssemblingScratchData &sd)
      : com_global_index(sd.com_global_index)
      , com_local_index_i(sd.com_local_index_i)
      , com_local_index_j(sd.com_local_index_j)
      , prm(sd.prm)
    {}
  };

  /**
   * @brief Essential data for the local stiffness matrix when two cells
   * cell_i and cell_j share only one edge.
   *
   * @param com_global_index gives the pair global DoF indices of the two
   * sharing vertex.
   * @param non_com_local_index_i, non_com_local_index_j are the local vertex
   * index of the non-sharing vertex at cell_i and cell_j, respectively.
   */
  template <int dim>
  struct FaceAssemblingScratchData
  {
    std::pair<dealii::types::global_dof_index, dealii::types::global_dof_index>
                                               com_global_index;
    unsigned int                               non_com_local_index_i;
    unsigned int                               non_com_local_index_j;
    const std::shared_ptr<TestParameters<dim>> prm;

    FaceAssemblingScratchData(
      const std::shared_ptr<TestParameters<dim>>  prm,
      std::pair<dealii::types::global_dof_index,
                dealii::types::global_dof_index> &com_global_index,
      unsigned int                               &non_com_local_index_i,
      unsigned int                               &non_com_local_index_j)
      : com_global_index(com_global_index)
      , non_com_local_index_i(non_com_local_index_i)
      , non_com_local_index_j(non_com_local_index_j)
      , prm(prm)
    {}

    FaceAssemblingScratchData(const FaceAssemblingScratchData &sd)
      : com_global_index(sd.com_global_index)
      , non_com_local_index_i(sd.non_com_local_index_i)
      , non_com_local_index_j(sd.non_com_local_index_j)
      , prm(sd.prm)
    {}
  };

  /**
   * @brief Essential data to assemble the local stiffness matrix for the
   * double integral defined on the cell_i and the complement of the unit ball.
   * This will be used to compute the Dirichlet fractional Laplacian problem
   * with the boundary defined in the complement of the unit ball.
   */
  template <int dim>
  struct ComplementAssemblingScratchData
  {
    dealii::FEValues<dim>                      fev;
    const std::shared_ptr<TestParameters<dim>> prm;
    ComplementAssemblingScratchData(
      const std::shared_ptr<TestParameters<dim>> prm,
      const dealii::Mapping<dim>                &mapping,
      const dealii::FE_SimplexP<dim>            &fe,
      const dealii::QSimplex<dim>               &quad,
      const dealii::UpdateFlags                  flags)
      : fev(mapping, fe, quad, flags)
      , prm(prm)
    {}

    ComplementAssemblingScratchData(const ComplementAssemblingScratchData &sd)
      : fev(sd.fev.get_mapping(),
            sd.fev.get_fe(),
            sd.fev.get_quadrature(),
            sd.fev.get_update_flags())
      , prm(sd.prm)
    {}
  };


  /**
   * @brief The data struture that includes the local stiffness matrix as well
   * as the (active) global DoF indices. This will be used to copy the local
   * matrix to the global matrix.
   */
  template <int dim>
  struct PerTaskData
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

  /**
   * @brief Local assembling routine when two cells are disjoint.
   */
  template <int dim>
  void
  disjoint_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    CellAssemblingScratchData<dim>                               &scratch,
    PerTaskData<dim>                                             &task);

  /**
   * @brief Local assembling routine when two cells share only one vertex.
   */
  template <int dim>
  void
  vertex_shared_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    VertexAssemblingScratchData<dim>                             &scratch,
    PerTaskData<dim>                                             &task);


  /**
   * @brief Local assembling routine when two cells share only one edge.
   */
  template <int dim>
  void
  edge_shared_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_i,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    FaceAssemblingScratchData<dim>                               &scratch,
    PerTaskData<dim>                                             &task);

  /**
   * @brief Local assembling routine when two cells are identical.
   */
  template <int dim>
  void
  cell_shared_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    CellAssemblingScratchData<dim>                               &scratch,
    PerTaskData<dim>                                             &task);

  /**
   * @brief Local assembling routine on cell when the other integration
   * region is the complement of the unit ball.
   */
  template <int dim>
  void
  complement_cells_assembler(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    ComplementAssemblingScratchData<dim>                         &scratch,
    PerTaskData<dim>                                             &task);

  template <int dim>
  void
  kernel_depended_identical_patch_assembler(
    const DesingularizedVariableKernel<dim>                      &kernel,
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell,
    CellAssemblingScratchData<dim>                               &scratch,
    PerTaskData<dim>                                             &task);
} // namespace FDAssembler