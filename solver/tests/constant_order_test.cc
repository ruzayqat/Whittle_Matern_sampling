
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/numerics/vector_tools.h>

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/integral_fractional_laplacian.h"
using namespace dealii;
class IntegralFractionalLaplacianTester : public ::testing::Test,
                                          public IntegralFractionalLaplacian<2>
{
public:
  IntegralFractionalLaplacianTester()
    : IntegralFractionalLaplacian<2>(std::make_shared<TestParameters<2>>())
  {
    prm->initialize(RESOURCE_DIR
                    "/tests/integral_fractional_laplacian_test.prm",
                    RESOURCE_DIR
                    "/tests/used_integral_fractional_laplacian_test.prm");
  }

  void
  make_grid_for_vertex();
};

void
IntegralFractionalLaplacianTester::make_grid_for_vertex()
{
  Triangulation<2> temp_tria;
  GridGenerator::hyper_cube(temp_tria);
  GridGenerator::convert_hypercube_to_simplex_mesh(temp_tria, triangulation);

  GridOut       grid_out;
  std::ofstream out("vertex_test.eps");
  grid_out.write_eps(triangulation, out);
}


TEST_F(IntegralFractionalLaplacianTester, DisjointCellsAssembling)
{
  make_grid_for_vertex();
  setup_system();

  const unsigned int dofs_per_cell_i = fe.dofs_per_cell;
  const unsigned int dofs_per_cell_j = fe.dofs_per_cell;


  std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell_i);
  std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell_j);

  const auto cell_i = dof_handler.begin_active();
  cell_i->get_dof_indices(local_dofs_i);

  std::cout << "Information on the first cell:" << std::endl;
  std::cout << "Indices for i: ";
  for (const auto &vi : local_dofs_i)
    std::cout << vi << ", ";
  std::cout << std::endl;
  std::cout << "Positions for i: ";
  for (unsigned int vi = 0; vi < dofs_per_cell_i; ++vi)
    std::cout << "(" << cell_i->vertex(vi)[0] << "," << cell_i->vertex(vi)[1]
              << "), ";
  std::cout << std::endl;

  unsigned int count_pairs = 0;
  for (auto &cell_j : dof_handler.active_cell_iterators())
    {
      // Find the first pair that share no vertices.
      cell_j->get_dof_indices(local_dofs_j);

      std::vector<
        std::tuple<types::global_dof_index, unsigned int, unsigned int>>
        shared_vertices;
      for (unsigned int vi = 0; vi < dofs_per_cell_i; ++vi)
        {
          for (unsigned int vj = 0; vj < dofs_per_cell_j; ++vj)
            {
              if (local_dofs_j[vj] == local_dofs_i[vi])
                shared_vertices.push_back(
                  std::make_tuple(local_dofs_i[vi], vi, vj));
            }
        }
      if (shared_vertices.size() == 0)
        {
          std::cout << "Indices for j: ";
          for (const auto &vj : local_dofs_j)
            std::cout << vj << ", ";
          std::cout << std::endl;
          std::cout << "Positions for j: ";
          for (unsigned int vj = 0; vj < dofs_per_cell_j; ++vj)
            std::cout << "(" << cell_j->vertex(vj)[0] << ","
                      << cell_j->vertex(vj)[1] << "), ";
          std::cout << std::endl;

          count_pairs++;
          QWitherdenVincentSimplex<2> quad(2);
          CellAssemblingScratchData   scratch(mapping,
                                            fe,
                                            quad,
                                            update_values | update_JxW_values |
                                              update_quadrature_points,
                                            cell_i);
          PerTaskData                 task(6);
          disjoint_cells_assembler(cell_i, cell_j, scratch, task);
          std::cout << "Print out the local matrix: " << std::endl;
          task.local_matrix.print_formatted(std::cout);
        }
      if (count_pairs == 1)
        break;
    }
}


TEST_F(IntegralFractionalLaplacianTester, VertexAssembling)
{
  make_grid_for_vertex();
  setup_system();

  unsigned int count_pairs = 0;
  for (auto &cell_i : dof_handler.active_cell_iterators())
    {
      for (auto &cell_j : dof_handler.active_cell_iterators())
        {
          // Find the first pair that share only one vertex.
          const unsigned int dofs_per_cell_i = fe.dofs_per_cell;
          const unsigned int dofs_per_cell_j = fe.dofs_per_cell;

          std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell_i);
          std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell_j);

          cell_i->get_dof_indices(local_dofs_i);
          cell_j->get_dof_indices(local_dofs_j);

          std::vector<
            std::tuple<types::global_dof_index, unsigned int, unsigned int>>
            shared_vertices;
          for (unsigned int vi = 0; vi < dofs_per_cell_i; ++vi)
            {
              for (unsigned int vj = 0; vj < dofs_per_cell_j; ++vj)
                {
                  if (local_dofs_j[vj] == local_dofs_i[vi])
                    shared_vertices.push_back(
                      std::make_tuple(local_dofs_i[vi], vi, vj));
                }
            }
          if (shared_vertices.size() == 1)
            {
              std::cout
                << "Information on the first pair sharing only one vertex:"
                << std::endl;
              std::cout << "Indices for i: ";
              for (const auto &vi : local_dofs_i)
                std::cout << vi << ", ";
              std::cout << std::endl;
              std::cout << "Positions for i: ";
              for (unsigned int vi = 0; vi < dofs_per_cell_i; ++vi)
                std::cout << "(" << cell_i->vertex(vi)[0] << ","
                          << cell_i->vertex(vi)[1] << "), ";
              std::cout << std::endl;

              std::cout << "Indices for j: ";
              for (const auto &vj : local_dofs_j)
                std::cout << vj << ", ";
              std::cout << std::endl;
              std::cout << "Positions for j: ";
              for (unsigned int vj = 0; vj < dofs_per_cell_j; ++vj)
                std::cout << "(" << cell_j->vertex(vj)[0] << ","
                          << cell_j->vertex(vj)[1] << "), ";
              std::cout << std::endl;

              count_pairs++;


              VertexAssemblingScratchData scratch(
                std::get<0>(shared_vertices[0]),
                std::get<1>(shared_vertices[0]),
                std::get<2>(shared_vertices[0]));
              PerTaskData task(5);
              vertex_shared_cells_assembler(cell_i, cell_j, scratch, task);
              std::cout << "Print out the local matrix: " << std::endl;
              task.local_matrix.print_formatted(std::cout);
            }
          if (count_pairs == 2)
            break;
        }
      if (count_pairs == 2)
        break;
    }
}

TEST_F(IntegralFractionalLaplacianTester, FaceAssembling)
{
  make_grid_for_vertex();
  setup_system();

  unsigned int count_pairs = 0;
  for (auto &cell_i : dof_handler.active_cell_iterators())
    {
      for (auto &cell_j : dof_handler.active_cell_iterators())
        {
          // Find the first pair that share only one vertex.
          const unsigned int dofs_per_cell_i = fe.dofs_per_cell;
          const unsigned int dofs_per_cell_j = fe.dofs_per_cell;

          std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell_i);
          std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell_j);

          cell_i->get_dof_indices(local_dofs_i);
          cell_j->get_dof_indices(local_dofs_j);

          std::vector<
            std::tuple<types::global_dof_index, unsigned int, unsigned int>>
            shared_vertices;
          for (unsigned int vi = 0; vi < dofs_per_cell_i; ++vi)
            {
              for (unsigned int vj = 0; vj < dofs_per_cell_j; ++vj)
                {
                  if (local_dofs_j[vj] == local_dofs_i[vi])
                    shared_vertices.push_back(
                      std::make_tuple(local_dofs_i[vi], vi, vj));
                }
            }
          if (shared_vertices.size() == 2)
            {
              std::cout
                << "Information on the first pair sharing only two vertex:"
                << std::endl;
              std::cout << "Indices for i: ";
              for (const auto &vi : local_dofs_i)
                std::cout << vi << ", ";
              std::cout << std::endl;
              std::cout << "Positions for i: ";
              for (unsigned int vi = 0; vi < dofs_per_cell_i; ++vi)
                std::cout << "(" << cell_i->vertex(vi)[0] << ","
                          << cell_i->vertex(vi)[1] << "), ";
              std::cout << std::endl;

              std::cout << "Indices for j: ";
              for (const auto &vj : local_dofs_j)
                std::cout << vj << ", ";
              std::cout << std::endl;
              std::cout << "Positions for j: ";
              for (unsigned int vj = 0; vj < dofs_per_cell_j; ++vj)
                std::cout << "(" << cell_j->vertex(vj)[0] << ","
                          << cell_j->vertex(vj)[1] << "), ";
              std::cout << std::endl;

              count_pairs++;

              auto com_global_index =
                std::make_pair(std::get<0>(shared_vertices[0]),
                               std::get<0>(shared_vertices[1]));
              unsigned int non_com_local_index_i =
                3 - std::get<1>(shared_vertices[0]) -
                std::get<1>(shared_vertices[1]);
              unsigned int non_com_local_index_j =
                3 - std::get<2>(shared_vertices[0]) -
                std::get<2>(shared_vertices[1]);

              FaceAssemblingScratchData scratch(com_global_index,
                                                non_com_local_index_i,
                                                non_com_local_index_j);
              PerTaskData               task(4);
              edge_shared_cells_assembler(cell_i, cell_j, scratch, task);
              std::cout << "Print out the local matrix: " << std::endl;
              task.local_matrix.print_formatted(std::cout);
            }
          if (count_pairs == 2)
            break;
        }
      if (count_pairs == 2)
        break;
    }
}

TEST_F(IntegralFractionalLaplacianTester, CellAssembling)
{
  make_grid_for_vertex();
  setup_system();

  const unsigned int dofs_per_cell = fe.dofs_per_cell;

  std::vector<types::global_dof_index> local_dofs(dofs_per_cell);
  auto                                 cell = dof_handler.begin_active();
  ++(++cell);

  cell->get_dof_indices(local_dofs);

  std::cout << "Information on the first cell:" << std::endl;
  std::cout << "Indices for i: ";
  for (const auto &vi : local_dofs)
    std::cout << vi << ", ";
  std::cout << std::endl;
  std::cout << "Positions for i: ";
  for (unsigned int vi = 0; vi < dofs_per_cell; ++vi)
    std::cout << "(" << cell->vertex(vi)[0] << "," << cell->vertex(vi)[1]
              << "), ";
  std::cout << std::endl;

  PerTaskData               task(3);
  QGaussSimplex<2>          quad(4);
  CellAssemblingScratchData scratch(mapping,
                                    fe,
                                    quad,
                                    update_values | update_JxW_values |
                                      update_quadrature_points,
                                    dof_handler.begin_active());
  cell_shared_cells_assembler(cell, scratch, task);
  std::cout << "Print out the local matrix: " << std::endl;
  task.local_matrix.print_formatted(std::cout);
}


TEST_F(IntegralFractionalLaplacianTester, ComplementAssembling)
{
  make_grid_for_vertex();
  setup_system();

  const unsigned int dofs_per_cell = fe.dofs_per_cell;

  std::vector<types::global_dof_index> local_dofs(dofs_per_cell);
  auto                                 cell = dof_handler.begin_active();
  for (unsigned int i = 0; i < 1; ++i)
    ++cell;
  cell->get_dof_indices(local_dofs);

  std::cout << "Information on the first cell:" << std::endl;
  std::cout << "Indices for i: ";
  for (const auto &vi : local_dofs)
    std::cout << vi << ", ";
  std::cout << std::endl;
  std::cout << "Positions for i: ";
  for (unsigned int vi = 0; vi < dofs_per_cell; ++vi)
    std::cout << "(" << cell->vertex(vi)[0] << "," << cell->vertex(vi)[1]
              << "), ";
  std::cout << std::endl;

  PerTaskData                     task(3);
  QGaussSimplex<2>                quad(4);
  ComplementAssemblingScratchData scratch(mapping,
                                          fe,
                                          quad,
                                          update_values | update_JxW_values |
                                            update_quadrature_points);

  complement_cells_assembler(cell, scratch, task);
  std::cout << "Print out the local matrix: " << std::endl;
  task.local_matrix.print_formatted(std::cout);
}

TEST_F(IntegralFractionalLaplacianTester, IntegrationTestInfiniteDomain)
{
  std::cout << "... Making grid ..." << std::endl;
  make_grid();
  std::cout << "... Setup system ..." << std::endl;
  setup_system();
  std::cout << "... Assembling rhs ..." << std::endl;
  compute_rhs();
  std::cout << "... Assembling main system ..." << std::endl;
  assemble_system();
  std::cout << "... Assembling complement ..." << std::endl;
  assemble_complement();
  // std::cout << "... Apply zero boundary values ... " << std::endl;
  // apply_zero_boundary_values();
  std::cout << "... Solving discrete system ..." << std::endl;
  solve();
  std::cout << "... Print out the solution ..." << std::endl;
  output_results();

  Vector<double> extend_solution(dof_handler.n_dofs());
  extend_solution    = 0;
  unsigned int count = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        extend_solution[i] = solution[count];
        count++;
      }

  const double power = prm->fractional_power.value(Point<2>());
  const double coe =
    pow(2, -2. * power) / (std::tgamma(1 + power) * std::tgamma(1 + power));
  std::function<double(const Point<2> &)> test_sol_function =
    [&coe, &power](const Point<2> &p) {
      if (p.norm() < 1)
        return coe * pow(1 - p.norm() * p.norm(), power);
      else
        return 0.;
    };
  auto sol_function =
    std::make_shared<ScalarFunctionFromFunctionObject<2>>(test_sol_function);
  Vector<float> difference_per_cell_l2(triangulation.n_active_cells());
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    extend_solution,
                                    *sol_function,
                                    difference_per_cell_l2,
                                    QWitherdenVincentSimplex<2>(2),
                                    VectorTools::L2_norm);
  double error = VectorTools::compute_global_error(triangulation,
                                                   difference_per_cell_l2,
                                                   VectorTools::L2_norm);

  std::cout << " L2 error: " << error << std::endl;
}

TEST_F(IntegralFractionalLaplacianTester, IntegrationTestVolumeConstrained)
{
  std::cout << "... Making grid ..." << std::endl;
  make_volume_constrained_grid();
  std::cout << "... Setup system ..." << std::endl;
  setup_system();
  std::cout << "... Assembling rhs ..." << std::endl;
  compute_rhs();
  std::cout << "... Assembling main system ..." << std::endl;
  assemble_system();
  // std::cout << "... Apply zero boundary values ... " << std::endl;
  // apply_nonlocal_zero_boundary_values(1);
  std::cout << "... Solving discrete system ..." << std::endl;
  solve();
  std::cout << "... Print out the solution ..." << std::endl;
  output_results();
}
