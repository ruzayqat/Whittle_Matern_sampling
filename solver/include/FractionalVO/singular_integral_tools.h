#pragma once

#include <deal.II/base/point.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_accessor.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/reference_cell.h>
#include <deal.II/grid/tria_accessor.h>

#include <deal.II/hp/q_collection.h>


DEAL_II_NAMESPACE_OPEN

namespace SingularIntegralTools
{
  // Given two simplices in the same triangulation, this routine will collect
  // the infomation about their shared vertices.
  template <int dim, int spacedim = dim>
  std::vector<std::tuple<types::global_dof_index, unsigned int, unsigned int>>
  get_cell_coupling_info(
    const typename Triangulation<dim, spacedim>::cell_iterator &left_cell,
    const typename Triangulation<dim, spacedim>::cell_iterator &right_cell);

  // Given two cells with the infomation about their vertices, the routine will
  // provide reordered local indices for the these to cells before the duffy
  // transformation is invoked.
  std::pair<std::vector<unsigned int>, std::vector<unsigned int>>
  get_cell_coupling_reordering(
    const std::vector<
      std::tuple<types::global_dof_index, unsigned int, unsigned int>>
                      &coupling_info,
    const unsigned int n_left_vertices,
    const unsigned int n_right_vertices);

  // Return which quadrature will be used in QCollection for these two cells.
  template <int dim, int spacedim = dim>
  unsigned int
  get_quadrature_collection_index(
    const typename Triangulation<dim, spacedim>::cell_iterator &left_cell,
    const typename Triangulation<dim, spacedim>::cell_iterator &right_cell);

  // Construction of a quadrature collection for the double integral for two
  // reference simplices.
  template <int dim>
  std::pair<hp::QCollection<dim>, hp::QCollection<dim>>
  get_duffy_quadrature_collection(
    const std::array<unsigned int, 2 * dim> &q_order);

  // Construction of a modified quadrature collection for the double integral
  // for two reference simplices.
  template <int dim>
  std::pair<hp::QCollection<dim>, hp::QCollection<dim>>
  get_duffy_quadrature_collection(
    const std::array<unsigned int, 2 * dim> &q_order,
    const double                             fractional_order);


} // namespace SingularIntegralTools


DEAL_II_NAMESPACE_CLOSE
