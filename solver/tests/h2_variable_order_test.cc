#include <deal.II/base/convergence_table.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>

#include <deal.II/meshworker/copy_data.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/meshworker/scratch_data.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <string>

#include "FractionalVO/h2_integral_fractional_laplacian.h"
#include "FractionalVO/parameter.h"

using namespace dealii;

const unsigned int dim = 2;

class H2Tester : public ::testing::Test, public FDProblem<dim>
{
public:
  H2Tester()
    : FDProblem<dim>(std::make_shared<TestParameters<dim>>())
  {
    // Quadrature is not initialized!
    prm->initialize(RESOURCE_DIR "/tests/h2_variable_order_test.prm",
                    RESOURCE_DIR "/tests/used_h2_variable_order_test.prm");
  }

  void
  make_square_grid();

  void
  compute_rhs_l2_projection();

  void
  compute_matlab_rhs(const std::string &filename, const unsigned int cycle);

  double
  compute_matlab_l2_error(const std::string &filename,
                          const unsigned int cycle);

  double
  compute_l2_error();

  double
  test_run(const unsigned int cycle);

  Triangulation<dim>   tria_quad;
  Vector<double>       rhs_l2_projection;
  SparseMatrix<double> rhs_matrix;
  SparsityPattern      sparsity_pattern;

  ConvergenceTable table;
};

void
H2Tester::make_square_grid()
{
  GridGenerator::hyper_cube(tria_quad, -2, 2);
  GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, triangulation);
  triangulation.refine_global(
    prm->triangulation_parameters.n_global_refinements);
  tria_quad.refine_global(prm->triangulation_parameters.n_global_refinements);

  for (auto &cell : triangulation.active_cell_iterators())
    if (abs(cell->center()[0]) > 1.0 || abs(cell->center()[1]) > 1.0)
      {
        cell->recursively_set_material_id(1);
      }
    else
      {
        for (const auto f : cell->face_indices())
          cell->face(f)->set_user_flag();
      }

  GridOut                grid_out;
  GridOutFlags::Eps<dim> eps_flags;
  eps_flags.color_lines_on_user_flag = true;
  grid_out.set_flags(eps_flags);
  std::ofstream out("square_test.eps");
  grid_out.write_eps(triangulation, out);
}

void
H2Tester::compute_rhs_l2_projection()
{
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  sparsity_pattern.copy_from(dsp);
  rhs_matrix.reinit(sparsity_pattern);
  rhs_matrix = 0;

  MeshWorker::ScratchData<dim>  rhs_scratch(mapping,
                                           fe,
                                           quadrature_formula,
                                           update_values | update_JxW_values);
  MeshWorker::CopyData<1, 1, 1> rhs_copy(fe.dofs_per_cell);

  auto cell_worker = [&](const auto &cell, auto &scratch, auto &copy) {
    const FEValues<dim> &fev           = scratch.reinit(cell);
    const unsigned int   dofs_per_cell = fev.dofs_per_cell;
    const unsigned int   q_size        = scratch.get_cell_quadrature().size();
    copy.reinit(dofs_per_cell);
    cell->get_dof_indices(copy.local_dof_indices[0]);
    copy.matrices[0] = 0;

    for (unsigned int q = 0; q < q_size; ++q)
      {
        const double JxW = fev.JxW(q);
        for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const double U = fev.shape_value(i, q);
            for (unsigned int j = 0; j < dofs_per_cell; ++j)
              {
                const double V = fev.shape_value(j, q);
                copy.matrices[0](i, j) += U * V * JxW;
              }
          }
      }
  };

  const auto copier = [&](const auto &c) {
    const unsigned int dofs_per_cell = c.local_dof_indices[0].size();
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      for (unsigned int j = 0; j < dofs_per_cell; ++j)
        {
          rhs_matrix.add(c.local_dof_indices[0][i],
                         c.local_dof_indices[0][j],
                         c.matrices[0](i, j));
        }
  };
  MeshWorker::mesh_loop(dof_handler.active_cell_iterators(),
                        cell_worker,
                        copier,
                        rhs_scratch,
                        rhs_copy,
                        MeshWorker::assemble_own_cells);

  rhs_l2_projection.reinit(rhs.size());

  SolverControl            solver_control(10000, 1e-12);
  SolverCG<Vector<double>> solver_rhs(solver_control);
  solver_rhs.solve(rhs_matrix, rhs_l2_projection, rhs, PreconditionIdentity());
}

void
H2Tester::compute_matlab_rhs(const std::string &filename,
                             const unsigned int cycle)
{
  Vector<double> input_rhs(dof_handler.n_dofs());
  input_rhs = 0;
  {
    std::string   name = filename + std::to_string(cycle) + ".txt";
    std::ifstream input_file(name);
    unsigned int  input_n_dofs;


    input_file >> input_n_dofs;
    for (unsigned int i = 0; i < input_n_dofs; ++i)
      {
        double       value;
        unsigned int dof_index;
        input_file >> value >> dof_index;
        input_rhs[dof_index] = value;
      }
  }
  rhs = 0;

  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  FEValues<dim>      fe_values(mapping, fe, quadrature_formula, update_flags);
  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
  Vector<double>     cell_rhs(dofs_per_cell);

  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->material_id() != 1)
      {
        fe_values.reinit(cell);
        cell_rhs = 0;
        std::vector<double> rhs_values(quadrature_formula.size());
        fe_values.get_function_values(input_rhs, rhs_values);
        for (const unsigned int q_index : fe_values.quadrature_point_indices())
          {
            for (const unsigned int i : fe_values.dof_indices())
              cell_rhs(i) += (fe_values.shape_value(i, q_index) *
                              rhs_values[q_index] * fe_values.JxW(q_index));
          }
        cell->get_dof_indices(local_dof_indices);
        for (const unsigned int i : fe_values.dof_indices())
          if (active_dof_index[local_dof_indices[i]] !=
              numbers::invalid_unsigned_int)
            rhs[local_dof_indices[i]] += cell_rhs(i);
      }

  // check fractional power
  //   Vector<double> input_power(dof_handler.n_dofs());
  //   Vector<double> vec_power(dof_handler.n_dofs());
  //   input_power = 0;
  //   VectorTools::interpolate(dof_handler, prm->fractional_power, vec_power);
  //   {
  //     std::string   name = filename + "_beta" + std::to_string(cycle) +
  //     ".txt"; std::ifstream input_file(name); unsigned int  input_n_dofs;


  //     input_file >> input_n_dofs;
  //     for (unsigned int i = 0; i < input_n_dofs; ++i)
  //       {
  //         double       value;
  //         unsigned int dof_index;
  //         input_file >> value >> dof_index;
  //         input_power[dof_index] = value - vec_power[dof_index];
  //       }
  //   }
  //   std::cout << "Fractional power l2 vector error : " <<
  //   input_power.l2_norm()
  //             << std::endl;
}


double
H2Tester::compute_matlab_l2_error(const std::string &filename,
                                  const unsigned int cycle)
{
  Vector<double> input_error(dof_handler.n_dofs());
  input_error = 0;
  {
    std::string   name = filename + std::to_string(cycle) + ".txt";
    std::ifstream input_file(name);
    unsigned int  input_n_dofs;


    input_file >> input_n_dofs;
    for (unsigned int i = 0; i < input_n_dofs; ++i)
      {
        double       value;
        unsigned int dof_index;
        input_file >> value >> dof_index;
        input_error[dof_index] = value - solution[dof_index];
      }
  }

  double res = sqrt(rhs_matrix.matrix_scalar_product(input_error, input_error));
  std::cout << "L2 error    : " << res << std::endl;
  std::cout << "Linfty error: " << input_error.linfty_norm() << std::endl;
  return res;
}


double
H2Tester::compute_l2_error()
{
  Vector<float> difference_per_cell_l2(triangulation.n_active_cells());
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    solution,
                                    prm->rhs,
                                    difference_per_cell_l2,
                                    QGaussSimplex<dim>(4),
                                    VectorTools::L2_norm);
  double error = VectorTools::compute_global_error(triangulation,
                                                   difference_per_cell_l2,
                                                   VectorTools::L2_norm);
  std::cout << " L2 error: " << error << std::endl;
  difference_per_cell_l2 = 0;
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    solution,
                                    prm->rhs,
                                    difference_per_cell_l2,
                                    QGaussSimplex<dim>(4),
                                    VectorTools::Linfty_norm);
  double error_inf =
    VectorTools::compute_global_error(triangulation,
                                      difference_per_cell_l2,
                                      VectorTools::Linfty_norm);
  std::cout << " Linfty error: " << error_inf << std::endl;

  return error;
}


double
H2Tester::test_run(const unsigned int cycle)
{
  std::cout << "Cycle " << cycle << ": " << std::endl;
  if (cycle == 0)
    {
      std::cout << "... Making grid ..." << std::endl;
      make_square_grid();
    }
  else
    {
      std::cout << "... Refine grid ..." << std::endl;
      triangulation.refine_global();
      prm->fmm_parameters.n_bodies_per_leaf *= 4;
      if (prm->fmm_parameters.n_bodies_per_leaf > 128)
        prm->fmm_parameters.n_bodies_per_leaf = 128;
      prm->hmatrix_parameters.leaf_size *= 2;
      if (prm->hmatrix_parameters.leaf_size > 128)
        prm->hmatrix_parameters.leaf_size = 128;
    }
  std::cout << "... Setup system ..." << std::endl;
  setup_system();
  std::cout << "... Assembling rhs ..." << std::endl;
  (void)cycle;
  // compute_matlab_rhs("matlab_variable", cycle);
  compute_rhs();
  std::cout << "... Compute rhs l2 projection ... " << std::endl;
  compute_rhs_l2_projection();
  std::cout << "... Assembling main system ..." << std::endl;
  assemble_system();
  std::cout << "... Solving discrete system ..." << std::endl;
  solve();
  return 0;
  // return compute_l2_error();
  // return compute_matlab_l2_error("matlab_variable_solution", cycle);
}


TEST_F(H2Tester, TestConvergence)
{
  test_run(0);
  unsigned int kk = 0;
  // for (unsigned int kk = 0; kk < 0; ++kk)
  {
    Vector<double>     solution_old_temp(solution);
    Vector<double>     rhs_old_temp(rhs_l2_projection);
    Triangulation<dim> old_triangulation;
    old_triangulation.copy_triangulation(triangulation);
    DoFHandler<dim> dof_handler_old(old_triangulation);
    dof_handler_old.distribute_dofs(fe);

    test_run(kk + 1);

    // table.add_value("cells", triangulation.n_active_cells());
    // table.add_value("dofs", n_active_dofs);

    // Vector<double> solution_old(dof_handler.n_dofs());
    // VectorTools::interpolate_to_different_mesh(dof_handler_old,
    //                                            solution_old_temp,
    //                                            dof_handler,
    //                                            solution_old);
    // Vector<double> rhs_old(dof_handler.n_dofs());
    // VectorTools::interpolate_to_different_mesh(dof_handler_old,
    //                                            rhs_old_temp,
    //                                            dof_handler,
    //                                            rhs_old);

    // Vector<double> sol_err(solution);
    // sol_err -= solution_old;
    // Vector<double> err_rhs(rhs_l2_projection);
    // err_rhs -= rhs_old;
    // const double sol_sc_l2 =
    //   sqrt(rhs_matrix.matrix_scalar_product(sol_err, sol_err));
    // const double sol_sc_linfty = sol_err.linfty_norm();
    // const double rhs_sc_l2 =
    //   sqrt(rhs_matrix.matrix_scalar_product(err_rhs, err_rhs));
    // const double rhs_sc_linfty = err_rhs.linfty_norm();
    // std::cout << "solution self-consistant l2 error:      " << sol_sc_l2
    //           << std::endl;
    // std::cout << "solution self-consistant linfty error:  " <<
    // sol_sc_linfty
    //           << std::endl;
    // std::cout << "rhs self-consistant l2 error:           " << rhs_sc_l2
    //           << std::endl;
    // std::cout << "rhs self-consistant linfty error :      " <<
    // rhs_sc_linfty
    //           << std::endl;

    // table.add_value("true_error_l2", error);
    // table.add_value("sol_sc_l2", sol_sc_l2);
    // table.add_value("sol_sc_linfty", sol_sc_linfty);
    // table.add_value("rhs_sc_l2", rhs_sc_l2);
    // table.add_value("rhs_sc_linfty", rhs_sc_linfty);
  }
  // table.add_column_to_supercolumn("cells", "n cells");
  // table.add_column_to_supercolumn("dofs", "n dofs");

  // table.set_precision("true_error_l2", 3);
  // table.set_precision("sol_sc_l2", 3);
  // table.set_precision("sol_sc_linfty", 3);
  // table.set_precision("rhs_sc_l2", 3);
  // table.set_precision("rhs_sc_linfty", 3);

  // table.set_scientific("true_error_l2", true);
  // table.set_scientific("sol_sc_l2", true);
  // table.set_scientific("sol_sc_linfty", true);
  // table.set_scientific("rhs_sc_l2", true);
  // table.set_scientific("rhs_sc_linfty", true);

  // std::cout << std::endl;
  // table.write_text(std::cout);

  output_results();
}
