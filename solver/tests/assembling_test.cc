#include <deal.II/base/work_stream.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

// #include <fractionalDT/parameter.h>
// #include <fractionalDT/spectral_fractional_laplacian.h>
#include <gtest/gtest.h>
#include <h2opus.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/h2_integral_fractional_laplacian.h"
#include "FractionalVO/integral_fractional_laplacian.h"
#include "FractionalVO/parameter.h"

using namespace dealii;

const int dim = 2;

namespace
{
  template <int dim>
  class HmatrixInfiniteDomain
  {
  public:
    HmatrixInfiniteDomain(const std::shared_ptr<TestParameters<dim>> prm)
      : prm(prm)
      , problem(prm)
      , mapping(FE_SimplexP<dim>(1))
    {}

    void
    complement_cells_assembler(
      const typename DoFHandler<dim>::active_cell_iterator &cell,
      FDAssembler::ComplementAssemblingScratchData<dim>    &scratch,
      FDAssembler::PerTaskData<dim>                        &task)
    {
      FDAssembler::complement_cells_assembler(cell, scratch, task);
    }

    void
    copier(const FDAssembler::PerTaskData<dim> &task)
    {
      const auto active_dof_index = problem.get_active_dof_indices();
      std::vector<unsigned int> active_dof_indices(task.dof_indices.size());
      for (unsigned int i = 0; i < task.dof_indices.size(); ++i)
        active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

      for (unsigned int i = 0; i < task.dof_indices.size(); ++i)
        {
          if (active_dof_indices[i] != numbers::invalid_unsigned_int)
            {
              for (unsigned int j = 0; j < task.dof_indices.size(); ++j)
                if (active_dof_indices[j] != numbers::invalid_unsigned_int)
                  {
                    complement_matrix.add(task.dof_indices[i],
                                          task.dof_indices[j],
                                          task.local_matrix(i, j));
                    complement_matrix.add(task.dof_indices[j],
                                          task.dof_indices[i],
                                          task.local_matrix(i, j));
                  }
            }
        }
    }

    void
    compute_rhs()
    {
      const auto &dh = problem.get_dof_handler();
      rhs_vector.reinit(dh.n_dofs());
      VectorTools::create_right_hand_side(problem.get_fe_mapping(),
                                          problem.get_dof_handler(),
                                          QWitherdenVincentSimplex<dim>(2),
                                          prm->rhs,
                                          rhs_vector,
                                          complement_constraints);
      std::cout << "RHS NORM: " << rhs_vector.l2_norm() << std::endl;
    }

    void
    assemble_complement()
    {
      const auto      &dh = problem.get_dof_handler();
      FE_SimplexP<dim> fe(1);

      // initialize the complement matrix
      complement_constraints.clear();
      DoFTools::make_hanging_node_constraints(dh, complement_constraints);
      // Check this later
      VectorTools::interpolate_boundary_values(dh,
                                               0,
                                               Functions::ZeroFunction<dim>(),
                                               complement_constraints);
      complement_constraints.close();

      DynamicSparsityPattern dsp_complement(dh.n_dofs());
      DoFTools::make_sparsity_pattern(dh,
                                      dsp_complement,
                                      complement_constraints,
                                      false);
      complement_sp.copy_from(dsp_complement);

      complement_matrix.reinit(complement_sp);
      complement_matrix = 0;

      // Now we can assemble the complement matrix
      UpdateFlags update_flags =
        update_values | update_quadrature_points | update_JxW_values;
      QWitherdenVincentSimplex<dim>                     quadrature_formula(2);
      FDAssembler::PerTaskData<dim>                     task(3);
      FDAssembler::ComplementAssemblingScratchData<dim> scratch(
        prm, mapping, fe, quadrature_formula, update_flags);
      WorkStream::run(dh.begin_active(),
                      dh.end(),
                      *this,
                      &HmatrixInfiniteDomain<dim>::complement_cells_assembler,
                      &HmatrixInfiniteDomain<dim>::copier,
                      scratch,
                      task);
      std::cout << "Complement norm: " << complement_matrix.frobenius_norm()
                << std::endl;
    }

    void
    vmult(Vector<double> &dst, const Vector<double> &src) const
    {
      problem.vmult(dst, src);
      complement_matrix.vmult_add(dst, src);
    }

    void
    solve()
    {
      problem.get_timer().enter_subsection("Solve");
      solution.reinit(problem.get_n_global_dofs());
      SolverControl            solver_control(1000, 1e-12);
      SolverCG<Vector<double>> solver(solver_control);

      // preconditioner
      // TODO spectral fractional Laplacian in triangles
      // auto prm_precon =
      //   std::make_shared<FractionalDiffusion::ProblemParameters>();
      // prm_precon->initialize(RESOURCE_DIR "/tests/preconditioner.prm",
      //                        RESOURCE_DIR "/tests/used_preconditioner.prm");
      // std::shared_ptr<Triangulation<2>> volume_coarse_mesh =
      //   std::make_shared<Triangulation<dim>>();
      // GridGenerator::hyper_ball_balanced(*volume_coarse_mesh,
      //                                    Point<dim>(),
      //                                    1.0);
      // FractionalDiffusion::InverseFractionalOperator<2> preconditioner(
      //   prm_precon, volume_coarse_mesh);
      // preconditioner.reinit(
      //   true,
      //   prm_precon->quadrature_rules.spectral_frac_quadrature_type,
      //   prm_precon->problem_fractional_laplacian_power,
      //   prm_precon->quadrature_rules.spectral_frac_sinc_quad_spacing);

      solver.solve(*this, solution, rhs_vector, PreconditionIdentity());
      std::cout << "SOLVE: " << solver_control.last_step()
                << " CG iterations needed to obtain convergence." << std::endl;
      problem.get_timer().leave_subsection();
    }

    void
    run()
    {
      problem.run();
      assemble_complement();
      compute_rhs();
      solve();

      const auto  &dh    = problem.get_dof_handler();
      const auto  &tria  = dh.get_triangulation();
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
      auto sol_function = std::make_shared<ScalarFunctionFromFunctionObject<2>>(
        test_sol_function);
      Vector<float> difference_per_cell_l2(tria.n_active_cells());
      VectorTools::integrate_difference(mapping,
                                        dh,
                                        solution,
                                        *sol_function,
                                        difference_per_cell_l2,
                                        QWitherdenVincentSimplex<2>(2),
                                        VectorTools::L2_norm);
      double error = VectorTools::compute_global_error(tria,
                                                       difference_per_cell_l2,
                                                       VectorTools::L2_norm);

      std::cout << " L2 error: " << error << std::endl;

      DataOut<dim> data_out;
      data_out.attach_dof_handler(dh);
      data_out.add_data_vector(solution, "solution");
      data_out.build_patches(mapping);
      std::ofstream output("h2_solution.vtk");
      data_out.write_vtk(output);
    }

    std::shared_ptr<TestParameters<dim>> prm;
    FDProblem<dim>                       problem;

    AffineConstraints<double> complement_constraints;
    SparsityPattern           complement_sp;
    SparseMatrix<double>      complement_matrix;
    Vector<double>            rhs_vector;
    Vector<double>            solution;
    MappingFE<dim>            mapping;
  };
} // namespace

TEST(AssemblingTest, TestRun)
{
  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/assembling_test.prm",
                  RESOURCE_DIR "/tests/used_assembling_test.prm");

  FDProblem<dim> problem(prm);

  problem.run();

  const auto   &near_field_matrix = problem.get_near_field_matrix();
  std::ofstream out("sparsity_pattern.svg");
  near_field_matrix.get_sparsity_pattern().print_svg(out);

  IntegralFractionalLaplacian<dim> full_problem(prm);
  std::cout << "Compute the full matrix" << std::endl;
  full_problem.run();
  // const auto &active_indices = full_problem.get_active_dof_indices();

  const auto &full_system_matrix = full_problem.get_system_matrix();

  // auto entry     = near_field_matrix.begin();
  // auto entry_end = near_field_matrix.end();
  // for (; entry != entry_end; ++entry)
  //   {
  //     unsigned int active_row    = active_indices[entry->row()];
  //     unsigned int active_column = active_indices[entry->column()];
  //     if (active_row != numbers::invalid_unsigned_int &&
  //         active_column != numbers::invalid_unsigned_int)
  //       {
  //         std::cout << "Check entry (" << entry->row() << ", "
  //                   << entry->column() << ") : ";
  //         std::cout << full_system_matrix(active_row, active_column) << "   "
  //                   << entry->value() << std::endl;
  //       }
  //   }

  auto active_dof_index = problem.get_active_dof_indices();

  Vector<double> src(problem.get_n_global_dofs());
  for (unsigned int i = 0; i < problem.get_n_global_dofs(); ++i)
    src[i] = 1.0;
  Vector<double> src_full(problem.get_n_active_dofs());
  for (unsigned int i = 0; i < problem.get_n_active_dofs(); ++i)
    src_full[i] = 1.0;
  Vector<double> dst(problem.get_n_global_dofs());
  dst = 0;
  Vector<double> dst_full(problem.get_n_active_dofs());
  dst_full = 0;

  for (unsigned int i = 0; i < problem.get_n_global_dofs(); ++i)
    if (active_dof_index[i] == numbers::invalid_unsigned_int)
      src[i] = 0;

  full_system_matrix.vmult(dst_full, src_full);
  problem.vmult(dst, src);
  unsigned int ind = 0;
  for (unsigned int i = 0; i < problem.get_n_global_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        std::cout << dst[i] << "   " << dst_full[ind] << std::endl;
        ASSERT_NEAR(dst[i], dst_full[ind], 1e-3);
        ind++;
      }
}


TEST(AssemblingTest, TestInfiniteDomain)
{
  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/assembling_test.prm",
                  RESOURCE_DIR "/tests/used_assembling_test.prm");

  HmatrixInfiniteDomain<dim> test_problem(prm);
  test_problem.run();
}