#include "FractionalVO/mg_tools.h"

#include "deal.II/base/exceptions.h"

#include <deal.II/lac/sparsity_tools.h>

namespace dealii
{
  namespace MGTools
  {
    template <>
    std::vector<double>
    compute_barycentric_coordinates(const std::vector<Point<2>> &vertices,
                                    const Point<2>              &p)
    {
      std::vector<double> res(3);
      const auto          v0    = vertices[1] - vertices[0];
      const auto          v1    = vertices[2] - vertices[0];
      const auto          v2    = p - vertices[0];
      const double        d00   = v0 * v0;
      const double        d01   = v0 * v1;
      const double        d11   = v1 * v1;
      const double        d20   = v2 * v0;
      const double        d21   = v2 * v1;
      const double        denom = d00 * d11 - d01 * d01;

      res[1] = (d11 * d20 - d01 * d21) / denom;
      res[2] = (d00 * d21 - d01 * d20) / denom;
      res[0] = 1.0 - res[1] - res[2];

      return res;
    }

    template <>
    std::vector<double>
    compute_barycentric_coordinates(const std::vector<Point<3>> &,
                                    const Point<3> &)
    {
      AssertThrow(false, ExcNotImplemented());
    }

    template <int dim>
    FullMatrix<double>
    compute_prolongate_matrix(
      const typename Triangulation<dim>::cell_iterator &child,
      const typename Triangulation<dim>::cell_iterator &parent)
    {
      const unsigned int      parent_n_vertices = parent->n_vertices();
      const unsigned int      child_n_vertices  = child->n_vertices();
      std::vector<Point<dim>> vertices(parent_n_vertices);
      for (unsigned int i = 0; i < parent_n_vertices; ++i)
        vertices[i] = parent->vertex(i);

      FullMatrix<double> prolongate_matrix(child_n_vertices, parent_n_vertices);
      for (unsigned int i = 0; i < child_n_vertices; ++i)
        {
          const auto b_coords =
            compute_barycentric_coordinates<dim>(vertices, child->vertex(i));
          for (unsigned int j = 0; j < parent_n_vertices; ++j)
            prolongate_matrix(i, j) = b_coords[j];
        }
      return prolongate_matrix;
    }


    // template <int dim>
    // MGSimplexTransfer<dim>::MGSimplexTransfer()
    // {}


    // template <int dim>
    // void
    // MGSimplexTransfer<dim>::clear()
    // {
    //   prolongation_matrices.resize(0);
    //   prolongation_sparsities.resize(0);
    // }

    // namespace internal
    // {
    //   template <int dim>
    //   double
    //   vec_det(const Tensor<1, dim> &u, const Tensor<1, dim> &v)
    //   {
    //     return u[0] * v[1] - u[1] * v[0];
    //   }

    //   template <int dim>
    //   bool
    //   is_point_inside_cell(const typename MGSimplexTransfer<dim>::Iterator
    //   cell,
    //                        const Point<dim>                               &v)
    //   {
    //     const Point<dim> v0 = cell->vertex(0);
    //     const auto       v1 = cell->vertex(1) - cell->vertex(0);
    //     const auto       v2 = cell->vertex(2) - cell->vertex(0);

    //     const double denom = vec_det(v1, v2);

    //     const double a = (vec_det(v, v2) - vec_det(v0, v2)) / denom;
    //     const double b = -(vec_det(v, v1) - vec_det(v0, v1)) / denom;

    //     if (a > 0 && b > 0 && a + b < 1)
    //       return true;
    //     else
    //       return false;
    //   }

    //   template <int dim>
    //   typename MGSimplexTransfer<dim>::Iterator
    //   find_parent(
    //     const std::set<typename MGSimplexTransfer<dim>::Iterator>
    //     &iterator_set, const typename MGSimplexTransfer<dim>::Iterator
    //     &refine_cell)
    //   {
    //     for (const auto coarse_cell : iterator_set)
    //       if (is_point_inside_cell(coarse_cell, refine_cell->center()))
    //         return coarse_cell;
    //     AssertThrow(false,
    //                 ExcMessage(
    //                   "Failed to find the parent cell at the mid levels!"));
    //     return refine_cell;
    //   }


    //   template <int dim>
    //   typename MGSimplexTransfer<dim>::Iterator
    //   find_parent(const DoFHandler<dim> &coarsest_dh,
    //               const typename MGSimplexTransfer<dim>::CellTree &cell_tree,
    //               const typename MGSimplexTransfer<dim>::Iterator
    //               &refine_cell, const unsigned int level)
    //   {
    //     if (level == 0)
    //       {
    //         for (const auto coarse_cell :
    //         coarsest_dh.active_cell_iterators())
    //           if (!coarse_cell->is_artificial())
    //             {
    //               std::cout << "HERE 3\n";
    //               if (is_point_inside_cell(coarse_cell,
    //               refine_cell->center()))
    //                 return coarse_cell;
    //             }
    //         AssertThrow(false, ExcMessage("Failed to find the parent
    //         cell!")); return coarsest_dh.end();
    //       }
    //     else
    //       {
    //         for (const auto coarse_cell :
    //         coarsest_dh.active_cell_iterators())
    //           if (!coarse_cell->is_artificial())
    //             if (is_point_inside_cell(coarse_cell, refine_cell->center()))
    //               {
    //                 auto level_parent = coarse_cell;

    //                 for (unsigned int l = 0; l < level - 1; ++l)
    //                   {
    //                     auto children_list = cell_tree[l];
    //                     level_parent =
    //                       find_parent<dim>(children_list[level_parent],
    //                                        refine_cell);
    //                   }
    //                 return level_parent;
    //               }
    //         AssertThrow(false, ExcMessage("Failed to find the parent
    //         cell!")); return coarsest_dh.end();
    //       }
    //   }
    // } // namespace internal


    //     template <int dim>
    //     void
    //     MGSimplexTransfer<dim>::build(
    //       MGLevelObject<MPIVariableOrder<dim>> &mg_problem)
    //     {
    //       const unsigned int n_levels  = mg_problem.n_levels();
    //       const unsigned int min_level = mg_problem.min_level();
    //       const unsigned int max_level = mg_problem.max_level();

    //       MGSimplexTransfer<dim>::CellTree parent_to_child;
    //       parent_to_child.resize(n_levels - 1);
    //       auto &min_level_dh = mg_problem[min_level].get_dof_handler();

    //       // We first need to rebuild the parent-child relation between two
    //       levels for (unsigned int level = min_level; level <= max_level - 1;
    //       ++level)
    //         {
    //           auto &refine_dh = mg_problem[level + 1].get_dof_handler();
    //           for (const auto &child : refine_dh.active_cell_iterators())
    //             if (child->is_locally_owned())
    //               {
    //                 const auto parent = internal::find_parent(min_level_dh,
    //                                                           parent_to_child,
    //                                                           child,
    //                                                           level -
    //                                                           min_level);
    //                 parent_to_child[level - min_level][parent].insert(child);
    //               }
    //         }
    // #ifdef DEBUG
    //       // test parent to child map
    //       cell_tree.resize(n_levels - 1);
    //       for (unsigned int level = min_level; level <= max_level - 1;
    //       ++level)
    //         {
    //           cell_tree[level] = parent_to_child[level];
    //         }
    // #endif
    //     }


    //     template <int dim>
    //     void
    //     MGSimplexTransfer<dim>::prolongate(const unsigned int,
    //                                        VectorType &,
    //                                        const VectorType &) const
    //     {}

    //     template <int dim>
    //     void
    //     MGSimplexTransfer<dim>::restrict_and_add(const unsigned int,
    //                                              VectorType &,
    //                                              const VectorType &) const
    //     {}

    //     template <int dim>
    //     void
    //     MGSimplexTransfer<dim>::prolongate_and_add(const unsigned int,
    //                                                VectorType &,
    //                                                const VectorType &) const
    //     {}



    template FullMatrix<double>
    compute_prolongate_matrix<2>(
      const typename Triangulation<2>::cell_iterator &,
      const typename Triangulation<2>::cell_iterator &);

    template FullMatrix<double>
    compute_prolongate_matrix<3>(
      const typename Triangulation<3>::cell_iterator &,
      const typename Triangulation<3>::cell_iterator &);


    // template class MGSimplexTransfer<2>;
  } // namespace MGTools
} // namespace dealii