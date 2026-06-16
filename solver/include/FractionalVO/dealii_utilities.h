#pragma once

#include <deal.II/base/index_set.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe.h>

#include <deal.II/grid/tria.h>

#include "FractionalVO/parameter.h"

namespace dealii
{
  namespace GridTools
  {
    // Return the local vertex of the cell given a global vertex index.
    // If the global vertex index does not match any of the vertex, this
    // routine will return invalid_unsigned_int (i.e. -1).
    template <int dim>
    unsigned int
    get_local_index(
      const typename Triangulation<dim>::active_cell_iterator &cell,
      const unsigned int                                       vertex_index);

    // For each vertex dof, compute the set of dofs that locates in the patch
    // of the vertex with level two.
    template <int dim>
    std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices(const DoFHandler<dim> &dh);

    // Same as above, but also uses map from vertex dofs to their supported
    // cells.
    template <int dim>
    std::vector<std::set<types::global_dof_index>>
    get_level_two_patch_dof_indices(
      const DoFHandler<dim> &dh,
      const std::vector<
        std::set<typename DoFHandler<dim>::active_cell_iterator>>
        &vertex_to_cell_map);

    template <int dim>
    std::vector<std::vector<types::global_dof_index>>
    get_level_two_patch_dof_indices(const DoFHandler<dim> &dh,
                                    const IndexSet &locally_relevant_dofs);

    // Given a active cell iterator, return the set of cells that locates in
    // the corresponding level-one patch.
    template <int dim>
    void
    get_level_one_patch(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      const std::vector<
        std::set<typename DoFHandler<dim>::active_cell_iterator>>
        &vertex_to_cell_map,
      std::set<typename DoFHandler<dim>::active_cell_iterator>
        &level_one_patch_iterators);

    // Given a active cell iterator, return the set of cells that locates in
    // the corresponding level-three patch.
    template <int dim>
    std::set<typename DoFHandler<dim>::active_cell_iterator>
    get_level_three_patch(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      const std::vector<
        std::set<typename DoFHandler<dim>::active_cell_iterator>>
                                                           &vertex_to_cell_map,
      const std::vector<std::set<types::global_dof_index>> &patch_2_dof_index);

    template <int dim>
    std::array<Point<dim>, dim + 1>
    get_cell_vertices(
      const typename Triangulation<dim>::active_cell_iterator &cell);

    // Return a bool value for attaching two elements.
    template <int dim>
    bool
    is_two_cells_attached(
      const typename Triangulation<dim>::active_cell_iterator &cell_1,
      const typename Triangulation<dim>::active_cell_iterator &cell_2);

    // Return a vector of shared vertices between to cells. For each returned
    // entry, it contains a triplet for the global dof index as well as two
    // local indices for the cells.
    template <int dim>
    std::vector<std::tuple<types::global_dof_index, unsigned int, unsigned int>>
    get_shared_vertices(
      const typename DoFHandler<dim>::active_cell_iterator &cell_1,
      const typename DoFHandler<dim>::active_cell_iterator &cell_2);

    template <int dim>
    std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
    get_vertex_to_cell_dof_map(const dealii::DoFHandler<dim> &dh);

    template <int dim>
    void
    serial_grid_generator(Triangulation<dim> &tria_serial,
                          const std::shared_ptr<TestParameters<dim>> prm);

    void
    generate_gmsh_graded_square(double       domain_size,
                                double       varsigma,
                                unsigned int n_refinements);

    void
    generate_gmsh_graded_disk_in_square(double       domain_size,
                                        double       varsigma,
                                        unsigned int n_refinements);

    void
    write_graded_rectangle_msh(const std::string &filename,
                               double             domain_size,
                               double             varsigma,
                               unsigned int       n_refinements);

    template <int dim>
    void
    convert_quad_to_simplex(const Triangulation<dim> &tria_quad,
                            Triangulation<dim>       &tria_simplex);

    template <int dim>
    Vector<double>
    compute_distributed_serial_map(const DoFHandler<dim>    &dof_handler,
                                   const DoFHandler<dim>    &serial_dof_handler,
                                   const FiniteElement<dim> &fe,
                                   const IndexSet           &locally_owned_dofs,
                                   const MPI_Comm            mpi_communicator);

    void
    scatter_serial_vector_to_distributed_vector(
      const Vector<double>          &serial_vector,
      TrilinosWrappers::MPI::Vector &distributed_vector,
      const IndexSet                &locally_owned_dofs,
      Vector<double>                &distributed_map);

  } // namespace GridTools
} // namespace dealii