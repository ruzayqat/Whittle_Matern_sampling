#pragma once

#include <deal.II/base/mg_level_object.h>
#include <deal.II/base/point.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/generic_linear_algebra.h>

#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_transfer.h>


namespace dealii
{
  namespace MGTools
  {
    template <int dim>
    std::vector<double>
    compute_barycentric_coordinates(const std::vector<Point<dim>> &vertices,
                                    const Point<dim>              &p);

    template <int dim>
    FullMatrix<double>
    compute_prolongate_matrix(
      const typename Triangulation<dim>::cell_iterator &child,
      const typename Triangulation<dim>::cell_iterator &parent);


    // template <int dim>
    // class MGSimplexTransfer
    // {
    // public:
    //   using VectorType = TrilinosWrappers::MPI::Vector;
    //   using Iterator   = typename DoFHandler<dim>::active_cell_iterator;
    //   using CellTree   = std::vector<std::map<Iterator, std::set<Iterator>>>;

    //   MGSimplexTransfer();

    //   virtual ~MGSimplexTransfer() = default;

    //   void
    //   clear();

    //   void
    //   build(dealii::MGLevelObject<MPIVariableOrder<dim>> &mg_problem);

    //   virtual void
    //   prolongate(const unsigned int to_level,
    //              VectorType        &dst,
    //              const VectorType  &src) const;

    //   virtual void
    //   restrict_and_add(const unsigned int from_level,
    //                    VectorType        &dst,
    //                    const VectorType  &src) const;

    //   virtual void
    //   prolongate_and_add(const unsigned int to_level,
    //                      VectorType        &dst,
    //                      const VectorType  &src) const;

    //   CellTree &
    //   get_cell_tree_debug()
    //   {
    //     return cell_tree;
    //   }

    // protected:
    //   std::vector<std::shared_ptr<AffineConstraints<double>>>
    //     prolongation_sparsities;

    //   std::vector<std::shared_ptr<typename TrilinosWrappers::SparseMatrix>>
    //     prolongation_matrices;

    //   CellTree cell_tree;
    // };



  } // namespace MGTools

} // namespace dealii