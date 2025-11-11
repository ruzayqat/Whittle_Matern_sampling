#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/mg_tools.h"

using namespace dealii;

const int dim = 2;

TEST(MGToolsTest, BarycentricCoordinates)
{
  Point<dim>              v1(0, 0), v2(1, 0), v3(0, 1);
  std::vector<Point<dim>> vertices = {v1, v2, v3};
  Point<dim>              p(1. / 3., 1. / 3.);
  const auto coords = MGTools::compute_barycentric_coordinates(vertices, p);
  for (unsigned int i = 0; i < dim + 1; ++i)
    ASSERT_NEAR(coords[i], 1. / 3., 1e-12);

  Point<dim> p1(1.0, 0);
  const auto coords1 = MGTools::compute_barycentric_coordinates(vertices, p1);
  ASSERT_NEAR(coords1[0], 0, 1e-12);
  ASSERT_NEAR(coords1[1], 1, 1e-12);
  ASSERT_NEAR(coords1[2], 0, 1e-12);

  Point<dim> p2(0.5, 0.5);
  const auto coords2 = MGTools::compute_barycentric_coordinates(vertices, p2);
  ASSERT_NEAR(coords2[0], 0, 1e-12);
  ASSERT_NEAR(coords2[1], 0.5, 1e-12);
  ASSERT_NEAR(coords2[2], 0.5, 1e-12);

  Point<dim> p3(0.25, 0.25);
  const auto coords3 = MGTools::compute_barycentric_coordinates(vertices, p3);
  ASSERT_NEAR(coords3[0], 0.5, 1e-12);
  ASSERT_NEAR(coords3[1], 0.25, 1e-12);
  ASSERT_NEAR(coords3[2], 0.25, 1e-12);
}

TEST(MGToolsTest, ProlongateMatrix)
{
  Triangulation<dim>                    parent, child;
  Point<dim>                            v1(0, 0), v2(1, 0), v3(0, 1);
  Point<dim>                            vc1(0.5, 0), vc2(0.5, 0.5), vc3(0, 0.5);
  std::vector<Point<dim>>               p_vertices = {v1, v2, v3};
  std::vector<Point<dim>>               c_vertices = {vc1, vc2, vc3};
  std::vector<std::array<int, dim + 1>> cell_vertices(1);
  std::array<int, dim + 1>              list;
  list[0]          = 0;
  list[1]          = 1;
  list[2]          = 2;
  cell_vertices[0] = list;
  std::vector<CellData<dim>> cells(1, CellData<dim>(dim + 1));
  for (unsigned int i = 0; i < dim + 1; ++i)
    cells[0].vertices[i] = cell_vertices[0][i];
  parent.create_triangulation(p_vertices, cells, SubCellData());
  child.create_triangulation(c_vertices, cells, SubCellData());

  const auto cell_parent = parent.begin_active();
  const auto cell_child  = child.begin_active();

  const auto prolongation_matrix =
    MGTools::compute_prolongate_matrix<dim>(cell_child, cell_parent);

  prolongation_matrix.print_formatted(std::cout);
}
