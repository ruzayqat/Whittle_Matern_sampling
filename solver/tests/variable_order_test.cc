#include <deal.II/base/convergence_table.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gtest/gtest.h>

#include <fstream>
#include <iostream>
#include <string>

#include "FractionalVO/integral_fractional_laplacian.h"
using namespace dealii;
class IntegralFractionalLaplacianVariableTester
  : public ::testing::Test,
    public IntegralFractionalLaplacian<2>
{
public:
  IntegralFractionalLaplacianVariableTester()
    : IntegralFractionalLaplacian<2>(std::make_shared<TestParameters<2>>())
    , feq(1)
    , map_fe(1)
    , window_function([](const Tensor<1, 2> &p, const double delta) {
      const double rd = p.norm() / delta;
      return (rd < 1) ? 1.0 - 35. * pow(rd, 4.) + 84. * pow(rd, 5.) -
                          70. * pow(rd, 6.) + 20. * pow(rd, 7) :
                        0.;
    })
  {
    prm->initialize(RESOURCE_DIR "/tests/variable_order_test.prm",
                    RESOURCE_DIR "/tests/used_variable_order_test.prm");
  }

  void
  make_square_grid();
  double
  get_rhs_value(const Point<2> &p);
  void
  compute_rhs_analytical();
  double
  compute_l2_error();
  double
  compute_matlab_l2_error(const std::string &filename,
                          const unsigned int cycle);
  void
  compute_rhs_l2_projection();
  void
  compute_matlab_rhs(const std::string &filename, const unsigned int cycle);

  Triangulation<2>     tria_quad;
  FE_Q<2>              feq;
  MappingQ<2>          map_fe;
  Vector<double>       rhs_l2_projection;
  SparseMatrix<double> rhs_matrix;
  Vector<double>       extend_solution;
  Vector<double>       extend_rhs;
  SparsityPattern      sparsity_pattern;

  ConvergenceTable table;

  std::function<double(const Tensor<1, 2> &, const double)> window_function;
};


void
IntegralFractionalLaplacianVariableTester::compute_matlab_rhs(
  const std::string &filename,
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
  system_rhs = 0;

  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  FEValues<2>        fe_values(mapping, fe, quadrature_formula, update_flags);
  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

  Vector<double> cell_rhs(dofs_per_cell);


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
            system_rhs(active_dof_index[local_dof_indices[i]]) += cell_rhs(i);
      }


  Vector<double> input_power(dof_handler.n_dofs());
  Vector<double> vec_power(dof_handler.n_dofs());
  input_power = 0;
  VectorTools::interpolate(dof_handler, prm->fractional_power, vec_power);
  {
    std::string   name = filename + "_beta" + std::to_string(cycle) + ".txt";
    std::ifstream input_file(name);
    unsigned int  input_n_dofs;


    input_file >> input_n_dofs;
    for (unsigned int i = 0; i < input_n_dofs; ++i)
      {
        double       value;
        unsigned int dof_index;
        input_file >> value >> dof_index;
        // input_power[dof_index] = value - vec_power[dof_index];
        input_power[dof_index] = value;
      }
  }
  DataOut<2> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(vec_power, "Variable_Order");
  data_out.build_patches(mapping);
  std::ofstream output("variable_order.vtk");
  data_out.write_vtk(output);
  // std::cout << "Fractional power l2 vector error : " << input_power.l2_norm()
  //           << std::endl;
}


double
IntegralFractionalLaplacianVariableTester::compute_matlab_l2_error(
  const std::string &filename,
  const unsigned int cycle)
{
  extend_solution.reinit(dof_handler.n_dofs());
  extend_solution    = 0;
  unsigned int count = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        extend_solution[i] = solution[count];
        count++;
      }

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
        input_error[dof_index] = value - extend_solution[dof_index];
      }
  }

  double res = sqrt(rhs_matrix.matrix_scalar_product(input_error, input_error));
  std::cout << "L2 error    : " << res << std::endl;
  std::cout << "Linfty error: " << input_error.linfty_norm() << std::endl;
  return res;
}


void
IntegralFractionalLaplacianVariableTester::compute_rhs_l2_projection()
{
  extend_rhs.reinit(dof_handler.n_dofs());
  rhs_l2_projection.reinit(dof_handler.n_dofs());
  extend_rhs         = 0;
  unsigned int count = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        extend_rhs[i] = system_rhs[count];
        count++;
      }
  DynamicSparsityPattern dsp(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  sparsity_pattern.copy_from(dsp);

  rhs_matrix.reinit(sparsity_pattern);

  rhs_matrix = 0;
  QGaussSimplex<2> quadrature_formula(fe.degree + 1);
  FEValues<2>      fe_values(mapping,
                        fe,
                        quadrature_formula,
                        update_values | update_JxW_values);

  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);

  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      cell_matrix = 0;

      for (const unsigned int q_index : fe_values.quadrature_point_indices())
        for (const unsigned int i : fe_values.dof_indices())
          {
            for (const unsigned int j : fe_values.dof_indices())
              cell_matrix(i, j) +=
                (fe_values.shape_value(i, q_index) * // grad phi_i(x_q)
                 fe_values.shape_value(j, q_index) * // grad phi_j(x_q)
                 fe_values.JxW(q_index));            // dx
          }

      cell->get_dof_indices(local_dof_indices);
      for (const unsigned int i : fe_values.dof_indices())
        {
          for (const unsigned int j : fe_values.dof_indices())
            rhs_matrix.add(local_dof_indices[i],
                           local_dof_indices[j],
                           cell_matrix(i, j));
        }
    }
  SolverControl            solver_control(1000, 1e-12);
  SolverCG<Vector<double>> solver(solver_control);
  solver.solve(rhs_matrix,
               rhs_l2_projection,
               extend_rhs,
               PreconditionIdentity());
}

double
IntegralFractionalLaplacianVariableTester::compute_l2_error()
{
  extend_solution.reinit(dof_handler.n_dofs());
  extend_solution    = 0;
  unsigned int count = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        extend_solution[i] = solution[count];
        count++;
      }
  Vector<float> difference_per_cell_l2(triangulation.n_active_cells());
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    extend_solution,
                                    prm->rhs,
                                    difference_per_cell_l2,
                                    QGaussSimplex<2>(4),
                                    VectorTools::L2_norm);
  double error = VectorTools::compute_global_error(triangulation,
                                                   difference_per_cell_l2,
                                                   VectorTools::L2_norm);
  std::cout << " L2 error: " << error << std::endl;
  difference_per_cell_l2 = 0;
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    extend_solution,
                                    prm->rhs,
                                    difference_per_cell_l2,
                                    QGaussSimplex<2>(4),
                                    VectorTools::Linfty_norm);
  double error_inf =
    VectorTools::compute_global_error(triangulation,
                                      difference_per_cell_l2,
                                      VectorTools::Linfty_norm);
  std::cout << " Linfty error: " << error_inf << std::endl;

  return error;
}


void
IntegralFractionalLaplacianVariableTester::make_square_grid()
{
  GridGenerator::hyper_cube(tria_quad, -2, 2);
  GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, triangulation);
  triangulation.refine_global(
    prm->triangulation_parameters.n_global_refinements);
  tria_quad.refine_global(prm->triangulation_parameters.n_global_refinements);

  for (auto &cell : triangulation.active_cell_iterators())
    if (abs(cell->center()[0]) > 1.0 || abs(cell->center()[1]) > 1.0)
      cell->recursively_set_material_id(1);

  for (auto &cell : tria_quad.active_cell_iterators())
    if (abs(cell->center()[0]) > 1.0 || abs(cell->center()[1]) > 1.0)
      cell->recursively_set_material_id(1);

  GridOut       grid_out;
  std::ofstream out("square_test.eps");
  grid_out.write_eps(triangulation, out);
}


double
IntegralFractionalLaplacianVariableTester::get_rhs_value(const Point<2> &p)
{
  QGauss<2>   quad(7);
  QDuffy      duffy(16, 0.5);
  FEValues<2> fev(feq, quad, update_quadrature_points | update_JxW_values);

  const double u_x = prm->rhs.value(p);
  const double s_x = prm->fractional_power.value(p);
  const double coe = prm->coefficient.value(p);
  double       res = 0;

  for (const auto &cell : tria_quad.active_cell_iterators())
    {
      const auto p_ref = map_fe.transform_real_to_unit_cell(cell, p);
      if (GeometryInfo<2>::is_inside_unit_cell(p_ref))
        {
          for (unsigned int f = 0; f < 3; ++f)
            {
              std::array<Point<2>, 3> vertices;
              vertices[0] = p;
              vertices[1] = cell->face(f)->vertex(0);
              vertices[2] = cell->face(f)->vertex(1);
              auto quad_s = duffy.compute_affine_transformation(vertices);

              for (unsigned int q = 0; q < quad_s.size(); ++q)
                {
                  const auto   q_point = quad_s.point(q);
                  const double u_y     = prm->rhs.value(q_point);
                  const double s_y     = prm->fractional_power.value(q_point);
                  const double jxw     = quad_s.weight(q);

                  res += 2 * coe * (u_x - u_y) /
                         pow(p.distance(q_point), 2 + s_x + s_y) * jxw;
                }
            }
        }
      else
        {
          fev.reinit(cell);
          for (unsigned int q = 0; q < quad.size(); ++q)
            {
              const auto   q_point = fev.quadrature_point(q);
              const double u_y     = prm->rhs.value(q_point);
              const double s_y     = prm->fractional_power.value(q_point);
              const double jxw     = fev.JxW(q);

              res += 2 * coe * (u_x - u_y) /
                     pow(p.distance(q_point), 2 + s_x + s_y) * jxw;
            }
        }
    }
  return res;
}


void
IntegralFractionalLaplacianVariableTester::compute_rhs_analytical()
{
  system_rhs = 0;

  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  FEValues<2>        fe_values(mapping, fe, quadrature_formula, update_flags);
  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();

  Vector<double> cell_rhs(dofs_per_cell);

  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->material_id() != 1)
      {
        fe_values.reinit(cell);
        cell_rhs = 0;
        for (const unsigned int q_index : fe_values.quadrature_point_indices())
          {
            for (const unsigned int i : fe_values.dof_indices())
              cell_rhs(i) +=
                (fe_values.shape_value(i, q_index) *
                 get_rhs_value(fe_values.quadrature_point(q_index)) *
                 fe_values.JxW(q_index));
          }
        cell->get_dof_indices(local_dof_indices);
        for (const unsigned int i : fe_values.dof_indices())
          if (active_dof_index[local_dof_indices[i]] !=
              numbers::invalid_unsigned_int)
            system_rhs(active_dof_index[local_dof_indices[i]]) += cell_rhs(i);
      }
}

TEST_F(IntegralFractionalLaplacianVariableTester, TestConvergence)
{
  std::cout << "Cycle 0: " << std::endl;
  std::cout << "... Making grid ..." << std::endl;
  make_square_grid();
  std::cout << "... Setup system ..." << std::endl;
  setup_system();
  std::cout << "... Assembling rhs ..." << std::endl;
  // compute_matlab_rhs("matlab_variable", 0);
  compute_rhs();
  std::cout << "... Compute rhs l2 projection ... " << std::endl;
  compute_rhs_l2_projection();
  std::cout << "... Assembling main system ..." << std::endl;
  assemble_system();
  std::cout << "... Solving discrete system ..." << std::endl;
  solve();
  // compute_l2_error();
  compute_matlab_l2_error("matlab_variable_solution", 0);

  for (unsigned int kk = 0; kk < 5; ++kk)
    {
      Vector<double>   solution_old_temp(extend_solution);
      Vector<double>   rhs_old_temp(rhs_l2_projection);
      Triangulation<2> old_triangulation;
      old_triangulation.copy_triangulation(triangulation);
      DoFHandler<2> dof_handler_old(old_triangulation);
      dof_handler_old.distribute_dofs(fe);
      std::cout << "Cycle " << kk + 1 << ":" << std::endl;
      std::cout << "... Refine grid ..." << std::endl;
      triangulation.refine_global();
      std::cout << "... Setup system ..." << std::endl;
      setup_system();

      table.add_value("cells", triangulation.n_active_cells());
      table.add_value("dofs", n_active_dofs);

      Vector<double> solution_old(dof_handler.n_dofs());
      VectorTools::interpolate_to_different_mesh(dof_handler_old,
                                                 solution_old_temp,
                                                 dof_handler,
                                                 solution_old);
      std::cout << "... Assembling rhs ..." << std::endl;
      // compute_matlab_rhs("matlab_variable", kk + 1);
      compute_rhs();
      std::cout << "... Compute rhs l2 projection ... " << std::endl;
      compute_rhs_l2_projection();
      Vector<double> rhs_old(dof_handler.n_dofs());
      VectorTools::interpolate_to_different_mesh(dof_handler_old,
                                                 rhs_old_temp,
                                                 dof_handler,
                                                 rhs_old);
      std::cout << "... Assembling main system ..." << std::endl;
      assemble_system();
      std::cout << "... Solving discrete system ..." << std::endl;
      solve();
      output_results();
      // const double error = compute_l2_error();
      const double error =
        compute_matlab_l2_error("matlab_variable_solution", kk + 1);
      Vector<double> sol_err(extend_solution);
      sol_err -= solution_old;
      Vector<double> err_rhs(rhs_l2_projection);
      err_rhs -= rhs_old;
      const double sol_sc_l2 =
        sqrt(rhs_matrix.matrix_scalar_product(sol_err, sol_err));
      const double sol_sc_linfty = sol_err.linfty_norm();
      const double rhs_sc_l2 =
        sqrt(rhs_matrix.matrix_scalar_product(err_rhs, err_rhs));
      const double rhs_sc_linfty = err_rhs.linfty_norm();
      std::cout << "solution self-consistant l2 error:      " << sol_sc_l2
                << std::endl;
      std::cout << "solution self-consistant linfty error : " << sol_sc_linfty
                << std::endl;
      std::cout << "rhs self-consistant l2 error:           " << rhs_sc_l2
                << std::endl;
      std::cout << "rhs self-consistant linfty error :      " << rhs_sc_linfty
                << std::endl;

      table.add_value("true_error_l2", error);
      table.add_value("sol_sc_l2", sol_sc_l2);
      table.add_value("sol_sc_linfty", sol_sc_linfty);
      table.add_value("rhs_sc_l2", rhs_sc_l2);
      table.add_value("rhs_sc_linfty", rhs_sc_linfty);

      table.evaluate_convergence_rates("true_error_l2",
                                       ConvergenceTable::reduction_rate_log2);
      table.evaluate_convergence_rates("sol_sc_l2",
                                       ConvergenceTable::reduction_rate_log2);
      table.evaluate_convergence_rates("sol_sc_linfty",
                                       ConvergenceTable::reduction_rate_log2);
      table.evaluate_convergence_rates("rhs_sc_l2",
                                       ConvergenceTable::reduction_rate_log2);
      table.evaluate_convergence_rates("rhs_sc_linfty",
                                       ConvergenceTable::reduction_rate_log2);
    }
  table.add_column_to_supercolumn("cells", "n cells");
  table.add_column_to_supercolumn("dofs", "n dofs");

  table.set_precision("true_error_l2", 3);
  table.set_precision("sol_sc_l2", 3);
  table.set_precision("sol_sc_linfty", 3);
  table.set_precision("rhs_sc_l2", 3);
  table.set_precision("rhs_sc_linfty", 3);

  table.set_scientific("true_error_l2", true);
  table.set_scientific("sol_sc_l2", true);
  table.set_scientific("sol_sc_linfty", true);
  table.set_scientific("rhs_sc_l2", true);
  table.set_scientific("rhs_sc_linfty", true);

  std::cout << std::endl;
  table.write_text(std::cout);
}

TEST_F(IntegralFractionalLaplacianVariableTester,
       IntegrationTestVolumeConstrained)
{
  std::cout << "... Making grid ..." << std::endl;
  make_square_grid();
  std::cout << "... Setup system ..." << std::endl;
  setup_system();
  // std::cout << "... Assembling rhs ..." << std::endl;
  // compute_rhs_analytical();
  system_rhs = 0;
  // std::cout << "... Assembling main system ..." << std::endl;
  // assemble_system();
  // std::cout << "... Solving discrete system ..." << std::endl;
  // solve();
  // std::cout << "... Print out the solution ..." << std::endl;
  // output_results();
  // std::cout << "Solution L2 norm: " << solution.l2_norm() << std::endl;
  solution = 0;

  extend_solution.reinit(dof_handler.n_dofs());
  extend_solution    = 0;
  unsigned int count = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        extend_solution[i] = solution[count];
        count++;
      }
  // Vector<float> difference_per_cell_l2(triangulation.n_active_cells());
  // VectorTools::integrate_difference(mapping,
  //                                   dof_handler,
  //                                   extend_solution,
  //                                   prm->rhs,
  //                                   difference_per_cell_l2,
  //                                   QGaussSimplex<2>(4),
  //                                   VectorTools::L2_norm);
  // double error = VectorTools::compute_global_error(triangulation,
  //                                                  difference_per_cell_l2,
  //                                                  VectorTools::L2_norm);
  // std::cout << " L2 error: " << error << std::endl;

  std::ofstream solution_out;
  solution_out.open("test_solution_interior.txt");
  std::vector<bool>                    dof_print(dof_handler.n_dofs(), false);
  std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->material_id() != 1)
      {
        cell->get_dof_indices(local_indices);
        for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
          if (dof_print[local_indices[i]] == false)
            {
              solution_out << cell->vertex(i)[0] << " " << cell->vertex(i)[1]
                           << " " << std::setprecision(16)
                           << extend_solution[local_indices[i]] << " "
                           << local_indices[i] << std::endl;
              dof_print[local_indices[i]] = true;
            }
      }
  solution_out.close();
}
