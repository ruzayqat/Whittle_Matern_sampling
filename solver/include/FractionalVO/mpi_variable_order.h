#pragma once

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mg_level_object.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/smartpointer.h>
#include <deal.II/base/subscriptor.h>
#include <deal.II/base/timer.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/generic_linear_algebra.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/solver_cg.h>

#include <deal.II/multigrid/mg_base.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_transfer.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>

#include <h2opus/distributed/distributed_hmatrix.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/local_assembler.h"
#include "FractionalVO/parameter.h"

template <int dim>
class MPIVariableOrder : public dealii::Subscriptor
{
public:
  MPIVariableOrder(const std::shared_ptr<TestParameters<dim>> prm);

  void
  run_disk();

  void
  run();

  void
  run_triangulation()
  {
    make_grid();
  }

  void
  run_assembling()
  {
    make_grid();
    setup_system();
    compute_rhs();
    assemble_system();
  }

  // Inverse-problem mode: assemble A(theta), then compute and write the
  // covariance Sigma = P A^{-1} M A^{-1} P^T at the observation DoFs.
  void
  run_covariance();

  // Scalable-MLE mode (Section 5): evaluate the Gaussian log-likelihood via
  // the determinant/Woodbury identities. P1 prototype: dense, single-rank
  // validation of the identity route against the direct marginal covariance.
  void
  run_likelihood();

  dealii::TimerOutput &
  get_timer()
  {
    return timer;
  }

  dealii::TrilinosWrappers::MPI::Vector &
  get_rhs()
  {
    return rhs;
  }

  const dealii::AffineConstraints<double> &
  get_constraints() const
  {
    return far_field_constraints;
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

  dealii::MappingFE<dim, dim>
  get_fe_mapping()
  {
    return mapping;
  }

  const dealii::TrilinosWrappers::SparseMatrix &
  get_near_field_matrix() const
  {
    return near_field_matrix;
  }

  const dealii::TrilinosWrappers::SparseMatrix &
  get_far_field_matrix() const
  {
    return far_field_matrix;
  }

  const dealii::TrilinosWrappers::SparseMatrix &
  get_complement_matrix() const
  {
    return complement_matrix;
  }

  std::shared_ptr<TestParameters<dim>>
  get_parameters() const
  {
    return prm;
  }

  MPI_Comm
  get_mpi_communicator() const
  {
    return mpi_communicator;
  }

  const dealii::IndexSet
  get_locally_owned_dofs() const
  {
    return locally_owned_dofs;
  }

  const dealii::IndexSet
  get_locally_relevant_dofs() const
  {
    return locally_relevant_dofs;
  }

  dealii::TrilinosWrappers::MPI::Vector &
  get_solution()
  {
    return solution;
  }

  dealii::QWitherdenVincentSimplex<dim> &
  get_quadrature()
  {
    return quadrature_formula;
  }

  dealii::parallel::fullydistributed::Triangulation<dim> &
  get_triangulation()
  {
    return triangulation;
  }

  dealii::DoFHandler<dim> &
  get_serial_dof_handler()
  {
    return serial_dof_handler;
  }

  dealii::Triangulation<dim> &
  get_serial_triangulation()
  {
    return serial_triangulation;
  }

  dealii::FE_SimplexP<dim> &
  get_fe()
  {
    return fe;
  }

  void
  vmult(dealii::TrilinosWrappers::MPI::Vector       &dst,
        const dealii::TrilinosWrappers::MPI::Vector &src) const;

  void
  Tvmult(dealii::TrilinosWrappers::MPI::Vector       &dst,
         const dealii::TrilinosWrappers::MPI::Vector &src) const;

public:
  void
  make_grid();

  void
  setup_system();

  void
  compute_rhs();

  void
  assemble_system();

  // The three parts of assemble_system(): weighted mass matrix from the
  // density values at the locally owned quadrature points, near-field (Duffy)
  // matrix, and far-field H2 coupling matrix.
  void
  assemble_far_field_mass(const std::vector<double> &quad_values);
  void
  assemble_near_field();
  void
  assemble_far_field_hmatrix();

  void
  assemble_complement();

  void
  solve();

  void
  output_results(const std::string &filename         = "solution",
                 const std::string &output_directory  = "./") const;

  void
  compute_error(
    const std::function<double(const dealii::Point<dim> &)> &exact_solution);

protected:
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

  std::vector<unsigned int>            vertex_to_dof_map;
  std::map<unsigned int, unsigned int> v_to_d_map;

  dealii::Triangulation<dim> serial_triangulation;
  dealii::DoFHandler<dim>    serial_dof_handler;
  mutable DistributedHMatrix hmatrix;
  // Serial vertex of every point (row) of the far-field coupling H2 matrix:
  // the vertex itself for the vertex cloud (H2_REGION_TREE=0), the vertex of
  // the piece (vertex, region) for the region-aware cloud.  Several pieces of
  // one vertex add up.
  std::vector<unsigned int> hmatrix_point_vertex;
  // Print the 2-norm estimates of the H2 matrices (20 power iterations each,
  // diagnostics only; the TLR likelihood switches them off).
  bool compute_hmatrix_norms = true;

  // Region-aware H2 matrices (default): clusters of one region in admissible
  // blocks, region-pair kernels in their coupling matrices.  H2_REGION_TREE=0
  // restores the median-split trees with the global kernel of the prm file in
  // all admissible blocks.
  static bool
  region_aware_h2();

  dealii::AffineConstraints<double>         far_field_constraints;
  dealii::TrilinosWrappers::SparsityPattern far_field_sp;
  dealii::TrilinosWrappers::SparseMatrix    far_field_matrix;

  dealii::TrilinosWrappers::SparseMatrix complement_matrix;

  std::vector<unsigned int> serial_parallel_cell_index_map;
  std::vector<unsigned int> serial_cell_subdomain_ids;

  dealii::TimerOutput timer;

protected:
  void
  near_field_assemble_system_one_cell(
    const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
    FDAssembler::CellAssemblingScratchData<dim>                  &scratch,
    FDAssembler::PerTaskData<dim>                                &task);

  void
  near_field_copy_local_to_global(const FDAssembler::PerTaskData<dim> &task);

  std::vector<double>
  mpi_compute_density_values();
};

template <typename VOMatrixType>
class VOJacobi : public dealii::Subscriptor
{
public:
  using VectorType = dealii::TrilinosWrappers::MPI::Vector;
  struct AdditionalData
  {
  public:
    AdditionalData(double weight = 0.6)
      : weight(weight)
    {}

    double weight;
  };

  VOJacobi()
  {}

  void
  clear()
  {}

  // ~VOJacobi() = default;

  void
  initialize(const VOMatrixType   &operator_in,
             const AdditionalData &data = AdditionalData());

  void
  vmult(VectorType &dst, const VectorType &src) const;

  void
  Tvmult(VectorType &dst, const VectorType &src) const
  {
    vmult(dst, src);
  }

private:
  dealii::LinearOperator<VectorType> op;
  VectorType                         diagonal;
  double                             weight;
};


template <typename VOMatrixType>
void
VOJacobi<VOMatrixType>::initialize(const VOMatrixType   &operator_in,
                                   const AdditionalData &data)
{
  weight = data.weight;


  op = dealii::linear_operator<VectorType>(dealii::LinearOperator<VectorType>(),
                                           operator_in);


  const auto &constraints        = operator_in.get_constraints();
  const auto &nf_matrix          = operator_in.get_near_field_matrix();
  const auto &ff_matrix          = operator_in.get_far_field_matrix();
  const auto &c_matrix           = operator_in.get_complement_matrix();
  const auto  prm                = operator_in.get_parameters();
  const auto &locally_owned_dofs = operator_in.get_locally_owned_dofs();

  diagonal.reinit(locally_owned_dofs, operator_in.get_mpi_communicator());
  diagonal = 0;

  const auto diag_ptr = diagonal.begin();
  auto       p        = locally_owned_dofs.begin();

  for (unsigned int i = 0; i < diagonal.locally_owned_size(); ++i)
    {
      const auto ind = *p;
      if (!constraints.is_constrained(ind))
        {
          diag_ptr[i] +=
            nf_matrix.diag_element(ind) + ff_matrix.diag_element(ind);
          if (prm->triangulation_parameters.nonlocal_boundary_condition ==
              false)
            diag_ptr[i] += c_matrix.diag_element(ind);
        }
      p++;
    }
  // diagonal.compress(dealii::VectorOperation::add);
}

template <typename VOMatrixType>
void
VOJacobi<VOMatrixType>::vmult(
  dealii::TrilinosWrappers::MPI::Vector       &dst,
  const dealii::TrilinosWrappers::MPI::Vector &src) const
{
  const auto diag_ptr = diagonal.begin();
  const auto dst_ptr  = dst.begin();
  const auto src_ptr  = src.begin();
  for (unsigned int i = 0; i < diagonal.locally_owned_size(); ++i)
    if (abs(diag_ptr[i]) > 1e-12)
      {
        dst_ptr[i] = weight * src_ptr[i] / diag_ptr[i];
      }
  dst.compress(dealii::VectorOperation::insert);
}

template <int dim>
class MGSimplexNestedTransfer
  : public dealii::MGTransferBase<dealii::TrilinosWrappers::MPI::Vector>
{
public:
  using VectorType = dealii::TrilinosWrappers::MPI::Vector;
  using Iterator   = typename dealii::DoFHandler<dim>::active_cell_iterator;
  using CellTree   = std::vector<std::map<Iterator, std::set<Iterator>>>;

  MGSimplexNestedTransfer();

  virtual ~MGSimplexNestedTransfer() = default;

  void
  clear();

  void
  build(dealii::MGLevelObject<MPIVariableOrder<dim>> &mg_problem);

  /** Whether the transfer between @p level-1 and @p level is geometric (nested meshes). */
  bool
  is_nested(const unsigned int level) const
  {
    return gc_nested[level - min_level - 1];
  }

  virtual void
  prolongate(const unsigned int to_level,
             VectorType        &dst,
             const VectorType  &src) const override;

  virtual void
  restrict_and_add(const unsigned int from_level,
                   VectorType        &dst,
                   const VectorType  &src) const override;

  virtual void
  prolongate_and_add(const unsigned int to_level,
                     VectorType        &dst,
                     const VectorType  &src) const override;

  void
  copy_to_mg(const dealii::DoFHandler<dim>     &dof_handler,
             dealii::MGLevelObject<VectorType> &dst,
             const VectorType                  &src) const;


  void
  copy_from_mg(const dealii::DoFHandler<dim>           &dof_handler,
               VectorType                              &dst,
               const dealii::MGLevelObject<VectorType> &src) const;

  const dealii::TrilinosWrappers::SparseMatrix &
  get_prolongation_matrix(const unsigned int level) const
  {
    Assert(level >= min_level + 1 &&
             level - min_level - 1 < prolongation_matrices.size(),
           dealii::ExcIndexRange(level,
                                 min_level + 1,
                                 min_level + 1 + prolongation_matrices.size()));
    return *prolongation_matrices[level - min_level - 1];
  }

  const dealii::TrilinosWrappers::SparseMatrix &
  get_restriction_matrix(const unsigned int level) const
  {
    Assert(level >= min_level + 1 &&
             level - min_level - 1 < restriction_matrices.size(),
           dealii::ExcIndexRange(level,
                                 min_level + 1,
                                 min_level + 1 + restriction_matrices.size()));
    return *restriction_matrices[level - min_level - 1];
  }

protected:
  // Partition-independent geometric transfer between the independently
  // distributed level triangulations (deal.II global coarsening).  Trilinos
  // vectors are bridged to LinearAlgebra::distributed::Vector per call.
  using DVec = dealii::LinearAlgebra::distributed::Vector<double>;
  // Either a geometric (nested) or a point-evaluation (non-nested) two-level
  // transfer per level pair, chosen automatically in build().
  std::vector<std::shared_ptr<dealii::MGTwoLevelTransferBase<DVec>>>
                                                        gc_transfers;
  std::vector<std::shared_ptr<dealii::MappingFE<dim, dim>>> gc_mappings;
  std::vector<bool>                                     gc_nested;
  std::vector<dealii::IndexSet> gc_owned;
  std::vector<dealii::IndexSet> gc_relevant;
  MPI_Comm                      gc_comm;
  unsigned int                  max_level;

  DVec
  make_dvec(const unsigned int level) const;
  void
  to_dvec(const VectorType &t, const unsigned int level, DVec &d) const;
  void
  from_dvec(const DVec &d, const unsigned int level, VectorType &t, const bool add) const;

  std::vector<std::shared_ptr<typename dealii::TrilinosWrappers::SparseMatrix>>
    prolongation_matrices;
  std::vector<std::shared_ptr<typename dealii::TrilinosWrappers::SparseMatrix>>
    restriction_matrices;
  std::vector<std::shared_ptr<dealii::AffineConstraints<double>>> constraints;
  dealii::MGLevelObject<dealii::IndexSet>               level_owned_dofs;
  dealii::MGLevelObject<dealii::DynamicSparsityPattern> sparsity_pattern;
  dealii::MGLevelObject<dealii::DynamicSparsityPattern>
    sparsity_pattern_transpose;


  unsigned int min_level;
};

template <int dim>
class VOMultigridSolver
{
public:
  VOMultigridSolver(const unsigned int                         min_level,
                    const unsigned int                         max_level,
                    const std::shared_ptr<TestParameters<dim>> prm);

  void
  initialize();

  void
  solve();

  void
  post_process();

protected:
  dealii::MGLevelObject<MPIVariableOrder<dim>> operators;

  MGSimplexNestedTransfer<dim> transfers;

  unsigned int min_level;
  unsigned int max_level;

  const MPI_Comm             mpi_communicator;
  dealii::ConditionalOStream pcout;
  dealii::TimerOutput        timer;

  std::shared_ptr<TestParameters<dim>> prm;
};

template <int dim>
class InverseSpectralFractionalLaplacian
{
public:
  InverseSpectralFractionalLaplacian(
    const std::shared_ptr<TestParameters<dim>> prm,
    const double                               fractional_power);

  void
  initialize(MPIVariableOrder<dim> &problem);

  void
  vmult(dealii::TrilinosWrappers::MPI::Vector       &dst,
        const dealii::TrilinosWrappers::MPI::Vector &src) const;

protected:
  std::shared_ptr<TestParameters<dim>> prm;
  double                               fractional_power;

  dealii::TrilinosWrappers::SparseMatrix stiffness_matrix;
  dealii::TrilinosWrappers::SparseMatrix mass_matrix;

  dealii::AffineConstraints<double> constraints;

  std::vector<double> sinc_quad_point;
  std::vector<double> sinc_quad_weight;
};