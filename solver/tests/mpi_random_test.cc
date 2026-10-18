#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;

template <int dim>
Vector<double>
create_distributed_to_serial_dof_map(const DoFHandler<dim> &dof_handler,
                                     const DoFHandler<dim> &serial_dof_handler)
{
  const auto &fe = dof_handler.get_fe();

  MPI_Comm           mpi_communicator = dof_handler.get_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  TrilinosWrappers::MPI::Vector distributed_dof_to_dof_map(
    dof_handler.locally_owned_dofs(), mpi_communicator);

  for (auto cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
        cell->get_dof_indices(dof_indices);
        for (auto cell_serial : serial_dof_handler.active_cell_iterators())
          if (cell_serial->subdomain_id() == rank &&
              cell_serial->center().distance(cell->center()) < 1e-8)
            {
              std::vector<types::global_dof_index> serial_dof_indices(
                fe.dofs_per_cell);
              cell_serial->get_dof_indices(serial_dof_indices);

              for (const auto i : cell->vertex_indices())
                for (const auto j : cell_serial->vertex_indices())
                  if (cell->vertex(i).distance(cell_serial->vertex(j)) < 1e-8)
                    {
                      distributed_dof_to_dof_map[dof_indices[i]] =
                        (double)serial_dof_indices[j];
                    }
              break;
            }
      }
  distributed_dof_to_dof_map.compress(VectorOperation::insert);
  Vector<double> distributed_map(distributed_dof_to_dof_map);

  return distributed_map;
}

template <int dim>
std::vector<types::global_dof_index>
get_active_dof_indices(const DoFHandler<dim> &serial_dof_handler)
{
  const auto                          &fe = serial_dof_handler.get_fe();
  std::vector<types::global_dof_index> active_dof_index;
  active_dof_index.resize(serial_dof_handler.n_dofs());
  std::fill(active_dof_index.begin(), active_dof_index.end(), 0);
  std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);
  for (const auto &cell : serial_dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(local_indices);
      if (cell->material_id() == 1)
        {
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            active_dof_index[local_indices[i]] = numbers::invalid_unsigned_int;
        }
      if (cell->at_boundary())
        {
          for (unsigned int f = 0; f < dim + 1; ++f)
            {
              if (cell->face(f)->at_boundary())
                {
                  std::vector<types::global_dof_index> face_local_indices(
                    fe.dofs_per_face);
                  cell->face(f)->get_dof_indices(face_local_indices);
                  for (unsigned int i = 0; i < fe.dofs_per_face; ++i)
                    {
                      active_dof_index[face_local_indices[i]] =
                        numbers::invalid_unsigned_int;
                    }
                }
            }
        }
    }
  return active_dof_index;
}

std::vector<unsigned int>
get_active_dof_index_map(std::vector<types::global_dof_index> active_dof_index)
{
  unsigned int counter = 0;
  for (unsigned int i = 0; i < active_dof_index.size(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        counter++;
      }
  std::vector<unsigned int> active_dof_map(counter);
  counter = 0;
  for (unsigned int i = 0; i < active_dof_index.size(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        active_dof_map[counter++] = i;
      }
  return active_dof_map;
}

TEST(RandomTest, CheckCovarianceConvergence)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_covariance_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_covariance_test.prm");

  MPIVariableOrder<dim> problem(prm);

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    ProblemEllipse::get_gmsh_disk(prm);

  // assemble the system
  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  problem.assemble_complement();

  // assemble the mass matrix

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &fe                    = problem.get_fe();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();
  const auto &locally_relevant_dofs = problem.get_locally_relevant_dofs();
  const auto &locally_owned_dofs    = problem.get_locally_owned_dofs();
  MPI_Comm    mpi_communicator      = dof_handler.get_communicator();

  DynamicSparsityPattern ff_dsp(locally_relevant_dofs);

  DoFTools::make_sparsity_pattern(dof_handler,
                                  ff_dsp,
                                  far_field_constraints,
                                  false);
  SparsityTools::distribute_sparsity_pattern(ff_dsp,
                                             locally_owned_dofs,
                                             mpi_communicator,
                                             locally_relevant_dofs);
  far_field_constraints.condense(ff_dsp);


  // Gauss rule of the cell type (QGaussSimplex on triangles)
  const Quadrature<dim> quad =
    fe.reference_cell().template get_gauss_type_quadrature<dim>(fe.degree + 1);
  FEValues<dim>      fe_v(mapping,
                     fe,
                     quad,
                     update_values | update_quadrature_points |
                       update_JxW_values);
  FullMatrix<double> local_mass_matrix(fe.dofs_per_cell, fe.dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

  TrilinosWrappers::SparseMatrix mass_matrix;
  mass_matrix.reinit(locally_owned_dofs,
                     locally_owned_dofs,
                     ff_dsp,
                     mpi_communicator);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        local_mass_matrix = 0;
        cell->get_dof_indices(local_dof_indices);
        fe_v.reinit(cell);


        for (unsigned int q_index = 0; q_index < quad.size(); ++q_index)
          {
            // const double kappa = prm->constants.kappa;
            // const double power =
            //   prm->fractional_power.value(fe_v.quadrature_point(q_index));

            for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
              for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
                local_mass_matrix(i, j) += fe_v.shape_value(i, q_index) *
                                           fe_v.shape_value(j, q_index) *
                                           fe_v.JxW(q_index);
          }
        far_field_constraints.distribute_local_to_global(local_mass_matrix,
                                                         local_dof_indices,
                                                         mass_matrix);
      }
  mass_matrix.compress(VectorOperation::add);

  // Now we compute the covariance matrix by C = A^{-1} * M * A^{-t}. Note that
  // A is symmetric. So C = A^{-1} * M * A^{-1}. Here we just want extract a
  // certain column and plot it.

  // We want to checkout the covariance at the center:
  Point<dim> check_point(0.0, 0.0);
  // Next we want to find the dof index corresponding to these two points and
  // define the two unit vectors
  TrilinosWrappers::MPI::Vector e_vec(locally_owned_dofs, mpi_communicator);
  e_vec = 0;

  bool         found_center     = false;
  unsigned int center_dof_index = numbers::invalid_unsigned_int;

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(local_dof_indices);
        for (const auto vertex_index : cell->vertex_indices())
          {
            const Point<dim> vertex = cell->vertex(vertex_index);
            if (vertex.distance(check_point) < 1e-8)
              {
                const unsigned int dof_index = local_dof_indices[vertex_index];
                e_vec[dof_index]             = 1.0;
                center_dof_index             = dof_index;
                found_center                 = true;
              }
          }
      }
  e_vec.compress(VectorOperation::insert);

  bool global_found_center =
    Utilities::MPI::logical_or(found_center, mpi_communicator);
  if (!global_found_center)
    AssertThrow(false,
                ExcMessage(
                  "Did not find the check points in the mesh. Please refine "
                  "the mesh."));

  // Now we compute left_cov = A^{-1} * M * e_vec
  TrilinosWrappers::MPI::Vector temp_vector_1(locally_owned_dofs,
                                              mpi_communicator);
  TrilinosWrappers::MPI::Vector temp_vector_2(locally_owned_dofs,
                                              mpi_communicator);
  TrilinosWrappers::MPI::Vector center_cov(locally_owned_dofs,
                                           mpi_communicator);

  auto &rhs = problem.get_rhs();
  rhs       = e_vec;
  problem.solve();
  temp_vector_1 = problem.get_solution();
  mass_matrix.vmult(temp_vector_2, temp_vector_1);
  rhs = temp_vector_2;
  far_field_constraints.distribute(rhs);
  problem.solve();
  center_cov = problem.get_solution();
  problem.output_results("center_covariance");


  // get the martern covariance function for center point
  const double kappa = prm->constants.kappa;
  const double s     = prm->fractional_power.value(Point<dim>());
  const double nu    = 2.0 * (s - dim / 4.0);
  const double sigma_square =
    gsl_sf_gamma(nu) / (gsl_sf_gamma(nu + dim / 2.0) *
                        pow(4 * numbers::PI, dim / 2.) * pow(kappa, 2 * nu));
  std::function<double(const Point<dim> &)> matern_covariance =
    [nu, kappa, sigma_square](const Point<dim> &x) {
      const double r = x.norm();
      if (r < 1e-10)
        return sigma_square;
      else
        return sigma_square / (pow(2, nu - 1) * gsl_sf_gamma(nu)) *
               pow(kappa * r, nu) * gsl_sf_bessel_Knu(nu, kappa * r);
    };


  TrilinosWrappers::MPI::Vector locally_relevant_solution(locally_owned_dofs,
                                                          locally_relevant_dofs,
                                                          mpi_communicator);
  locally_relevant_solution = center_cov;

  auto sol_function =
    std::make_shared<ScalarFunctionFromFunctionObject<dim>>(matern_covariance);
  Vector<float> difference_per_cell_l2(
    problem.get_triangulation().n_active_cells());
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    locally_relevant_solution,
                                    *sol_function,
                                    difference_per_cell_l2,
                                    QWitherdenVincentSimplex<dim>(2),
                                    VectorTools::L2_norm);
  double error = VectorTools::compute_global_error(problem.get_triangulation(),
                                                   difference_per_cell_l2,
                                                   VectorTools::L2_norm);

  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    std::cout << " L2 error: " << error << std::endl;

  // We want to check the error at the center
  if (found_center && Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {
      const double center_exact_value     = matern_covariance(check_point);
      const double center_numerical_value = center_cov[center_dof_index];
      const double center_error =
        std::abs(center_exact_value - center_numerical_value);
      std::cout << " Center point found at core:     "
                << Utilities::MPI::this_mpi_process(mpi_communicator)
                << std::endl;
      std::cout << " Center point exact value:       " << center_exact_value
                << std::endl;
      std::cout << " Center point numerical value:   " << center_numerical_value
                << std::endl;
      std::cout << " Center point covariance error:  " << center_error
                << std::endl;
    }
}

TEST(RandomTest, RunRandomProblem)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_random_tests.prm",
                  RESOURCE_DIR "/tests/used_mpi_random_tests.prm");

  MPIVariableOrder<dim> problem(prm);


  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  if (rank == 0)
    std::cout << "Constructing the discrete operator ... \n";

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  if (prm->triangulation_parameters.domain_type == "disk")
    problem.assemble_complement();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &fe                    = problem.get_fe();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();

  if (rank == 0)
    std::cout << "Performing MC simulation ... \n";

  unsigned int n_sampling = 1000;

  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  auto &rhs      = problem.get_rhs();
  auto &solution = problem.get_solution();

  TrilinosWrappers::MPI::Vector mean_solution(problem.get_locally_owned_dofs(),
                                              mpi_communicator);
  mean_solution = 0;

  std::vector<TrilinosWrappers::MPI::Vector> sampling_vector(
    n_sampling,
    TrilinosWrappers::MPI::Vector(problem.get_locally_owned_dofs(),
                                  mpi_communicator));

  int next_milestone = 0; // Next milestone percentage (0, 10, 20,...)

  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      // Simulate work (replace with your actual workload)
      std::this_thread::sleep_for(std::chrono::milliseconds(30));

      // Calculate progress after current iteration (0-100)
      int current_percent = (100 * (kk + 1)) / n_sampling;

      // Print when reaching next milestone
      if (current_percent >= next_milestone)
        {
          std::cout << "\rProgress: " << next_milestone << "%" << std::flush;
          next_milestone += 5; // Update to next 10% milestone
        }

      solution = 0;
      rhs      = 0;
      random_generator.get_distributed_random_rhs(dof_handler,
                                                  far_field_constraints,
                                                  rhs);
      problem.solve();

      mean_solution.add(1.0 / n_sampling, solution);

      sampling_vector[kk] = solution;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results();

  // center the samples
  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      sampling_vector[kk] -= mean_solution;
    }

  if (rank == 0)
    std::cout << "Building dof map ... \n";

  // compute max error for the covariance function
  // get serial solution map
  const auto    &serial_dof_handler = problem.get_serial_dof_handler();
  Vector<double> distributed_map =
    create_distributed_to_serial_dof_map(dof_handler, serial_dof_handler);

  if (rank == 0)
    std::cout << "Transfering data ... \n";

  // transfer all the distributed data to serial data
  Vector<double>              serial_mean_solution;
  std::vector<Vector<double>> serial_sampling_vector(n_sampling);

  Vector<double> temp_solution(mean_solution);
  if (rank == 0)
    {
      serial_mean_solution.reinit(serial_dof_handler.n_dofs());
      for (unsigned int i = 0; i < serial_mean_solution.size(); ++i)
        serial_mean_solution[(unsigned int)distributed_map[i]] =
          temp_solution[i];
    }
  temp_solution.reinit(0);

  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      Vector<double> temp_solution(sampling_vector[kk]);
      if (rank == 0)
        {
          serial_sampling_vector[kk].reinit(serial_dof_handler.n_dofs());
          for (unsigned int i = 0; i < serial_sampling_vector[kk].size(); ++i)
            serial_sampling_vector[kk][(unsigned int)distributed_map[i]] =
              temp_solution[i];
        }
      temp_solution.reinit(0);
    }

  if (rank == 0)
    std::cout << "Computing the max error of the covariance function ... \n";
  if (rank == 0)
    {
      // the martern covariance function
      const double kappa = prm->constants.kappa;
      const double s     = prm->fractional_power.value(Point<dim>());
      const double nu    = 2.0 * (s - dim / 4.0);
      const double sigma_square =
        gsl_sf_gamma(nu) /
        (gsl_sf_gamma(nu + dim / 2.0) * pow(4 * numbers::PI, dim / 2.) *
         pow(kappa, 2 * nu));
      std::function<double(const Point<dim> &, const Point<dim> &)>
        matern_covariance = [&nu, &kappa, &sigma_square](const Point<dim> &x,
                                                         const Point<dim> &y) {
          Tensor<1, dim> diff = x - y;
          const double   r    = diff.norm();
          if (r < 1e-10)
            return sigma_square;
          else
            return sigma_square / (pow(2, nu - 1) * gsl_sf_gamma(nu)) *
                   pow(kappa * r, nu) * gsl_sf_bessel_Knu(nu, kappa * r);
        };

      // compute the max error for the covariance function
      std::vector<types::global_dof_index> active_dof_index =
        get_active_dof_indices(serial_dof_handler);

      double                    max_error = 0;
      std::vector<unsigned int> dof_to_vertex_map(
        serial_dof_handler.n_dofs(), numbers::invalid_unsigned_int);
      for (const auto &cell : serial_dof_handler.active_cell_iterators())
        {
          std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
          cell->get_dof_indices(dof_indices);
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            dof_to_vertex_map[dof_indices[i]] = cell->vertex_index(i);
        }
      const auto &vertices =
        serial_dof_handler.get_triangulation().get_vertices();

      for (unsigned int i = 0; i < serial_mean_solution.size(); ++i)
        if (active_dof_index[i] != numbers::invalid_unsigned_int)
          {
            const unsigned int vertex_index_i = dof_to_vertex_map[i];
            const Point<dim>   vertex_i       = vertices[vertex_index_i];
            for (unsigned int j = 0; j < serial_mean_solution.size(); ++j)
              if (active_dof_index[j] != numbers::invalid_unsigned_int)
                {
                  const unsigned int vertex_index_j = dof_to_vertex_map[j];
                  const Point<dim>   vertex_j       = vertices[vertex_index_j];

                  double discrete_covariance = 0;
                  for (unsigned int kk = 0; kk < n_sampling; ++kk)
                    {
                      discrete_covariance += serial_sampling_vector[kk][i] *
                                             serial_sampling_vector[kk][j];
                    }
                  discrete_covariance /= n_sampling - 1;

                  const double error =
                    std::abs(discrete_covariance -
                             matern_covariance(vertex_i, vertex_j));
                  // if (discrete_covariance < 0)
                  //   std::cout
                  //     << "i: " << i << ", j: " << j
                  //     << ", distance: " << vertex_i.distance(vertex_j)
                  //     << ", discrete_covariance: " << discrete_covariance
                  //     << ", covariance: "
                  //     << matern_covariance(vertex_i, vertex_j)
                  //     << ", error: " << error << std::endl;

                  double distance = vertex_i.distance(vertex_j);

                  if (distance < 1e-10 && vertex_i.norm() < 0.25)
                    std::cout
                      << "i: " << i << ", radius: " << vertex_i.norm()
                      << ", distance: " << distance
                      << ", discrete_covariance: " << discrete_covariance
                      << ", covariance: "
                      << matern_covariance(vertex_i, vertex_j)
                      << ", error: " << error << ", ratio: "
                      << discrete_covariance /
                           matern_covariance(vertex_i, vertex_j)
                      << std::endl;

                  if (error > max_error && distance < 1e-10)
                    {
                      max_error = error;
                    }
                }
          }
      std::cout << "Max error for the covariance function: " << max_error
                << std::endl;
    }
}

TEST(RandomTest, RunVariableOrder)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_random_variable_order.prm",
                  RESOURCE_DIR "/tests/used_random_variable_order.prm");

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  if (rank == 0)
    std::cout << "Constructing the discrete operator ... \n";

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  if (prm->triangulation_parameters.domain_type == "disk")
    problem.assemble_complement();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();

  if (rank == 0)
    std::cout << "Performing MC simulation ... \n";

  unsigned int n_sampling = 1000;

  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  auto &rhs      = problem.get_rhs();
  auto &solution = problem.get_solution();

  TrilinosWrappers::MPI::Vector mean_solution(problem.get_locally_owned_dofs(),
                                              mpi_communicator);
  mean_solution = 0;

  std::vector<TrilinosWrappers::MPI::Vector> sampling_vector(
    n_sampling,
    TrilinosWrappers::MPI::Vector(problem.get_locally_owned_dofs(),
                                  mpi_communicator));

  int next_milestone = 0; // Next milestone percentage (0, 10, 20,...)

  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      // Simulate work (replace with your actual workload)
      std::this_thread::sleep_for(std::chrono::milliseconds(30));

      // Calculate progress after current iteration (0-100)
      int current_percent = (100 * (kk + 1)) / n_sampling;

      // Print when reaching next milestone
      if (current_percent >= next_milestone)
        {
          std::cout << "\rProgress: " << next_milestone << "%" << std::flush;
          next_milestone += 5; // Update to next 10% milestone
        }

      solution = 0;
      rhs      = 0;
      random_generator.get_distributed_random_rhs(dof_handler,
                                                  far_field_constraints,
                                                  rhs);
      problem.solve();
      mean_solution.add(1.0 / n_sampling, solution);
      sampling_vector[kk] = solution;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results();

  // center the samples
  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      sampling_vector[kk] -= mean_solution;
    }

  if (rank == 0)
    std::cout << "Building dof map ... \n";

  // compute max error for the covariance function
  // get serial solution map
  const auto    &serial_dof_handler = problem.get_serial_dof_handler();
  Vector<double> distributed_map =
    create_distributed_to_serial_dof_map(dof_handler, serial_dof_handler);

  if (rank == 0)
    std::cout << "Transfering data ... \n";

  // transfer all the distributed data to serial data
  Vector<double>              serial_mean_solution;
  std::vector<Vector<double>> serial_sampling_vector(n_sampling);

  Vector<double> temp_solution(mean_solution);
  if (rank == 0)
    {
      serial_mean_solution.reinit(serial_dof_handler.n_dofs());
      for (unsigned int i = 0; i < serial_mean_solution.size(); ++i)
        serial_mean_solution[(unsigned int)distributed_map[i]] =
          temp_solution[i];
    }
  temp_solution.reinit(0);

  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      Vector<double> temp_solution(sampling_vector[kk]);
      if (rank == 0)
        {
          serial_sampling_vector[kk].reinit(serial_dof_handler.n_dofs());
          for (unsigned int i = 0; i < serial_sampling_vector[kk].size(); ++i)
            serial_sampling_vector[kk][(unsigned int)distributed_map[i]] =
              temp_solution[i];
        }
      temp_solution.reinit(0);
    }
  MPI_Barrier(mpi_communicator);

  if (rank == 0)
    std::cout << "Building convariance matrix ... \n";
  if (rank == 0)
    {
      std::vector<types::global_dof_index> active_dof_index =
        get_active_dof_indices(serial_dof_handler);
      std::vector<unsigned int> active_dof_map =
        get_active_dof_index_map(active_dof_index);


      // construct the covariance matrix
      FullMatrix<double> covariance_matrix(active_dof_map.size(),
                                           active_dof_map.size());
      for (unsigned int i = 0; i < active_dof_map.size(); ++i)
        for (unsigned int j = 0; j <= i; ++j)
          {
            double discrete_covariance = 0;
            for (unsigned int kk = 0; kk < n_sampling; ++kk)
              {
                discrete_covariance +=
                  serial_sampling_vector[kk][active_dof_map[i]] *
                  serial_sampling_vector[kk][active_dof_map[j]];
              }
            discrete_covariance /= n_sampling - 1;
            covariance_matrix(i, j) = discrete_covariance;
            covariance_matrix(j, i) = discrete_covariance;
          }
      // Print out the matrix to a file
      std::ofstream output("covariance_matrix.txt");
      output << active_dof_map.size() << " " << active_dof_map.size()
             << std::endl;
      covariance_matrix.print_formatted(output, 3U, true, 0U, "0");
      std::cout << "Covariance matrix written to file." << std::endl;
    }
}

TEST(RandomTest, RunVariableOrderCovariance)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_random_variable_order.prm",
                  RESOURCE_DIR "/tests/used_random_variable_order.prm");

  MPIVariableOrder<dim> problem(prm);

  // assemble the system
  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  if (prm->triangulation_parameters.domain_type == "disk")
    problem.assemble_complement();

  // assemble the mass matrix

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &fe                    = problem.get_fe();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();
  const auto &locally_relevant_dofs = problem.get_locally_relevant_dofs();
  const auto &locally_owned_dofs    = problem.get_locally_owned_dofs();
  MPI_Comm    mpi_communicator      = dof_handler.get_communicator();

  DynamicSparsityPattern ff_dsp(locally_relevant_dofs);

  DoFTools::make_sparsity_pattern(dof_handler,
                                  ff_dsp,
                                  far_field_constraints,
                                  false);
  SparsityTools::distribute_sparsity_pattern(ff_dsp,
                                             locally_owned_dofs,
                                             mpi_communicator,
                                             locally_relevant_dofs);
  far_field_constraints.condense(ff_dsp);


  // Gauss rule of the cell type (QGaussSimplex on triangles)
  const Quadrature<dim> quad =
    fe.reference_cell().template get_gauss_type_quadrature<dim>(fe.degree + 1);
  FEValues<dim>      fe_v(mapping, fe, quad, update_values | update_JxW_values);
  FullMatrix<double> local_mass_matrix(fe.dofs_per_cell, fe.dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

  TrilinosWrappers::SparseMatrix mass_matrix;
  mass_matrix.reinit(locally_owned_dofs,
                     locally_owned_dofs,
                     ff_dsp,
                     mpi_communicator);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        local_mass_matrix = 0;
        cell->get_dof_indices(local_dof_indices);
        fe_v.reinit(cell);
        for (unsigned int q_index = 0; q_index < quad.size(); ++q_index)
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
              local_mass_matrix(i, j) += fe_v.shape_value(i, q_index) *
                                         fe_v.shape_value(j, q_index) *
                                         fe_v.JxW(q_index);

        far_field_constraints.distribute_local_to_global(local_mass_matrix,
                                                         local_dof_indices,
                                                         mass_matrix);
      }
  mass_matrix.compress(VectorOperation::add);

  // Now we compute the covariance matrix by C = A^{-1} * M * A^{-t}. Note that
  // A is symmetric. So C = A^{-1} * M * A^{-1}. Here we just want extract a
  // certain column and plot it.

  // We want to checkout the covariance at the following two points:
  Point<dim> left_check_point(-0.5, 0.0);
  Point<dim> right_check_point(0.5, 0.0);
  // Next we want to find the dof index corresponding to these two points and
  // define the two unit vectors
  TrilinosWrappers::MPI::Vector e_left(locally_owned_dofs, mpi_communicator);
  TrilinosWrappers::MPI::Vector e_right(locally_owned_dofs, mpi_communicator);

  bool found_left  = false;
  bool found_right = false;

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(local_dof_indices);
        for (const auto vertex_index : cell->vertex_indices())
          {
            const Point<dim> vertex = cell->vertex(vertex_index);
            if (vertex.distance(left_check_point) < 1e-8)
              {
                const unsigned int dof_index = local_dof_indices[vertex_index];
                e_left[dof_index]            = 1.0;
                found_left                   = true;
              }
            if (vertex.distance(right_check_point) < 1e-8)
              {
                const unsigned int dof_index = local_dof_indices[vertex_index];
                e_right[dof_index]           = 1.0;
                found_right                  = true;
              }
          }
      }
  e_left.compress(VectorOperation::insert);
  e_right.compress(VectorOperation::insert);

  found_left  = Utilities::MPI::logical_or(found_left, mpi_communicator);
  found_right = Utilities::MPI::logical_or(found_right, mpi_communicator);

  if (!found_left || !found_right)
    AssertThrow(false,
                ExcMessage(
                  "Did not find the check points in the mesh. Please refine "
                  "the mesh."));

  // Now we compute left_cov = A^{-1} * M * e_left and right_cov = A^{-1} * M *
  // e_right
  TrilinosWrappers::MPI::Vector temp_vector_1(locally_owned_dofs,
                                              mpi_communicator);
  TrilinosWrappers::MPI::Vector temp_vector_2(locally_owned_dofs,
                                              mpi_communicator);
  TrilinosWrappers::MPI::Vector left_cov(locally_owned_dofs, mpi_communicator);
  TrilinosWrappers::MPI::Vector right_cov(locally_owned_dofs, mpi_communicator);

  auto &rhs = problem.get_rhs();
  rhs       = e_left;
  problem.solve();
  temp_vector_1 = problem.get_solution();
  mass_matrix.vmult(temp_vector_2, temp_vector_1);
  rhs = temp_vector_2;
  far_field_constraints.distribute(rhs);
  problem.solve();
  left_cov = problem.get_solution();
  problem.output_results("left_covariance");

  rhs = e_right;
  problem.solve();
  temp_vector_1 = problem.get_solution();
  mass_matrix.vmult(temp_vector_2, temp_vector_1);
  rhs = temp_vector_2;
  far_field_constraints.distribute(rhs);
  problem.solve();
  right_cov = problem.get_solution();
  problem.output_results("right_covariance");
}

TEST(RandomTest, RunBumpOrderCovariance)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_random_bump_order.prm",
                  RESOURCE_DIR "/tests/used_random_bump_order.prm");

  MPIVariableOrder<dim> problem(prm);

  // assemble the system
  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  if (prm->triangulation_parameters.domain_type == "disk")
    problem.assemble_complement();

  // assemble the mass matrix

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &fe                    = problem.get_fe();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();
  const auto &locally_relevant_dofs = problem.get_locally_relevant_dofs();
  const auto &locally_owned_dofs    = problem.get_locally_owned_dofs();
  MPI_Comm    mpi_communicator      = dof_handler.get_communicator();

  DynamicSparsityPattern ff_dsp(locally_relevant_dofs);

  DoFTools::make_sparsity_pattern(dof_handler,
                                  ff_dsp,
                                  far_field_constraints,
                                  false);
  SparsityTools::distribute_sparsity_pattern(ff_dsp,
                                             locally_owned_dofs,
                                             mpi_communicator,
                                             locally_relevant_dofs);
  far_field_constraints.condense(ff_dsp);


  // Gauss rule of the cell type (QGaussSimplex on triangles)
  const Quadrature<dim> quad =
    fe.reference_cell().template get_gauss_type_quadrature<dim>(fe.degree + 1);
  FEValues<dim>      fe_v(mapping, fe, quad, update_values | update_JxW_values);
  FullMatrix<double> local_mass_matrix(fe.dofs_per_cell, fe.dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

  TrilinosWrappers::SparseMatrix mass_matrix;
  mass_matrix.reinit(locally_owned_dofs,
                     locally_owned_dofs,
                     ff_dsp,
                     mpi_communicator);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        local_mass_matrix = 0;
        cell->get_dof_indices(local_dof_indices);
        fe_v.reinit(cell);
        for (unsigned int q_index = 0; q_index < quad.size(); ++q_index)
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
              local_mass_matrix(i, j) += fe_v.shape_value(i, q_index) *
                                         fe_v.shape_value(j, q_index) *
                                         fe_v.JxW(q_index);

        far_field_constraints.distribute_local_to_global(local_mass_matrix,
                                                         local_dof_indices,
                                                         mass_matrix);
      }
  mass_matrix.compress(VectorOperation::add);

  // Now we compute the covariance matrix by C = A^{-1} * M * A^{-t}. Note that
  // A is symmetric. So C = A^{-1} * M * A^{-1}. Here we just want extract a
  // certain column and plot it.

  // We want to checkout the covariance at the following two points:
  Point<dim> left_check_point(-0.75, -0.75);
  Point<dim> right_check_point(0.75, 0.75);
  // Next we want to find the dof index corresponding to these two points and
  // define the two unit vectors
  TrilinosWrappers::MPI::Vector e_left(locally_owned_dofs, mpi_communicator);
  TrilinosWrappers::MPI::Vector e_right(locally_owned_dofs, mpi_communicator);

  bool found_left  = false;
  bool found_right = false;

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(local_dof_indices);
        for (const auto vertex_index : cell->vertex_indices())
          {
            const Point<dim> vertex = cell->vertex(vertex_index);
            if (vertex.distance(left_check_point) < 1e-8)
              {
                const unsigned int dof_index = local_dof_indices[vertex_index];
                e_left[dof_index]            = 1.0;
                found_left                   = true;
              }
            if (vertex.distance(right_check_point) < 1e-8)
              {
                const unsigned int dof_index = local_dof_indices[vertex_index];
                e_right[dof_index]           = 1.0;
                found_right                  = true;
              }
          }
      }
  e_left.compress(VectorOperation::insert);
  e_right.compress(VectorOperation::insert);

  found_left  = Utilities::MPI::logical_or(found_left, mpi_communicator);
  found_right = Utilities::MPI::logical_or(found_right, mpi_communicator);

  if (!found_left || !found_right)
    AssertThrow(false,
                ExcMessage(
                  "Did not find the check points in the mesh. Please refine "
                  "the mesh."));

  // Now we compute left_cov = A^{-1} * M * e_left and right_cov = A^{-1} * M *
  // e_right
  TrilinosWrappers::MPI::Vector temp_vector_1(locally_owned_dofs,
                                              mpi_communicator);
  TrilinosWrappers::MPI::Vector temp_vector_2(locally_owned_dofs,
                                              mpi_communicator);
  TrilinosWrappers::MPI::Vector left_cov(locally_owned_dofs, mpi_communicator);
  TrilinosWrappers::MPI::Vector right_cov(locally_owned_dofs, mpi_communicator);

  auto &rhs = problem.get_rhs();
  rhs       = e_left;
  problem.solve();
  temp_vector_1 = problem.get_solution();
  mass_matrix.vmult(temp_vector_2, temp_vector_1);
  rhs = temp_vector_2;
  far_field_constraints.distribute(rhs);
  problem.solve();
  left_cov = problem.get_solution();
  problem.output_results("left_covariance");

  rhs = e_right;
  problem.solve();
  temp_vector_1 = problem.get_solution();
  mass_matrix.vmult(temp_vector_2, temp_vector_1);
  rhs = temp_vector_2;
  far_field_constraints.distribute(rhs);
  problem.solve();
  right_cov = problem.get_solution();
  problem.output_results("right_covariance");
}


TEST(RandomTest, FloweryTest)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_main_flowery.prm",
                  RESOURCE_DIR "/tests/used_mpi_main_flowery.prm");

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    {
      ProblemEllipse::get_gmsh_flowery(prm);
    }
  MPI_Barrier(MPI_COMM_WORLD);

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  if (rank == 0)
    std::cout << "Constructing the discrete operator ... \n";

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  if (prm->triangulation_parameters.domain_type == "disk")
    problem.assemble_complement();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();


  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  auto &rhs      = problem.get_rhs();
  auto &solution = problem.get_solution();

  solution = 0;
  rhs      = 0;
  random_generator.get_distributed_random_rhs(dof_handler,
                                              far_field_constraints,
                                              rhs);
  problem.solve();
  problem.output_results("flowery_random_sample");
}

TEST(RandomTest, CheckConstOrderWeakConvergence)
{
  const unsigned int dim = 2;

  // Read S_VALUE, LEVEL, and N_SAMPLES from environment variables.
  // The orchestration script sets these per invocation.
  const char *s_env       = std::getenv("S_VALUE");
  const char *level_env   = std::getenv("LEVEL");
  const char *samples_env = std::getenv("N_SAMPLES");
  ASSERT_NE(s_env, nullptr) << "Set S_VALUE env var (0.55, 0.75, or 0.9)";
  ASSERT_NE(level_env, nullptr) << "Set LEVEL env var (0, 1, 2, ...)";

  const double       s_val     = std::stod(s_env);
  const unsigned int level     = std::stoul(level_env);
  const unsigned int n_samples = samples_env ? std::stoul(samples_env) : 500;

  struct SConfig
  {
    double      s;
    std::string prm_file;
    std::string used_prm_file;
    std::string dat_file;
  };

  std::vector<SConfig> all_configs = {
    {0.55,
     RESOURCE_DIR "/tests/mpi_weak_conv_s055_test.prm",
     RESOURCE_DIR "/tests/used_mpi_weak_conv_s055_test.prm",
     RESOURCE_DIR "/latex/weak_conv_s055.dat"},
    {0.75,
     RESOURCE_DIR "/tests/mpi_weak_conv_s075_test.prm",
     RESOURCE_DIR "/tests/used_mpi_weak_conv_s075_test.prm",
     RESOURCE_DIR "/latex/weak_conv_s075.dat"},
    {0.9,
     RESOURCE_DIR "/tests/mpi_weak_conv_s090_test.prm",
     RESOURCE_DIR "/tests/used_mpi_weak_conv_s090_test.prm",
     RESOURCE_DIR "/latex/weak_conv_s090.dat"},
  };

  // Find the config matching the requested s value
  const SConfig *cfg = nullptr;
  for (const auto &c : all_configs)
    if (std::abs(c.s - s_val) < 1e-10)
      cfg = &c;
  ASSERT_NE(cfg, nullptr) << "Unknown S_VALUE=" << s_val;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(cfg->prm_file, cfg->used_prm_file);

  // Override refinement level
  const unsigned int base_ref =
    prm->triangulation_parameters.n_global_refinements;
  prm->triangulation_parameters.n_global_refinements = base_ref + level;

  MPIVariableOrder<dim> problem(prm);

  MPI_Comm           mpi_communicator = MPI_COMM_WORLD;
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();
  if (prm->triangulation_parameters.domain_type == "disk")
    problem.assemble_complement();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &fe                    = problem.get_fe();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();
  const auto &locally_relevant_dofs = problem.get_locally_relevant_dofs();
  const auto &locally_owned_dofs    = problem.get_locally_owned_dofs();

  // Assemble distributed mass matrix
  DynamicSparsityPattern ff_dsp(locally_relevant_dofs);
  DoFTools::make_sparsity_pattern(dof_handler,
                                  ff_dsp,
                                  far_field_constraints,
                                  false);
  SparsityTools::distribute_sparsity_pattern(ff_dsp,
                                             locally_owned_dofs,
                                             mpi_communicator,
                                             locally_relevant_dofs);
  far_field_constraints.condense(ff_dsp);

  // Gauss rule of the cell type (QGaussSimplex on triangles)
  const Quadrature<dim> quad =
    fe.reference_cell().template get_gauss_type_quadrature<dim>(fe.degree + 1);
  FEValues<dim>      fe_v(mapping, fe, quad, update_values | update_JxW_values);
  FullMatrix<double> local_mass_matrix(fe.dofs_per_cell, fe.dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

  TrilinosWrappers::SparseMatrix mass_matrix;
  mass_matrix.reinit(locally_owned_dofs,
                     locally_owned_dofs,
                     ff_dsp,
                     mpi_communicator);

  // Only assemble over cells inside the unit disk so that
  // u^T M_int u = ||u||^2_{L^2(Omega)} over Omega = {|x| < 1}.
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned() && cell->center().norm() < 1.0)
      {
        local_mass_matrix = 0;
        cell->get_dof_indices(local_dof_indices);
        fe_v.reinit(cell);
        for (unsigned int q_index = 0; q_index < quad.size(); ++q_index)
          for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
            for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
              local_mass_matrix(i, j) += fe_v.shape_value(i, q_index) *
                                         fe_v.shape_value(j, q_index) *
                                         fe_v.JxW(q_index);
        far_field_constraints.distribute_local_to_global(local_mass_matrix,
                                                         local_dof_indices,
                                                         mass_matrix);
      }
  mass_matrix.compress(VectorOperation::add);

  // Monte Carlo: compute E[||u||^2_{L^2(Omega)}] = E[u^T M_int u]
  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  auto &rhs      = problem.get_rhs();
  auto &solution = problem.get_solution();

  TrilinosWrappers::MPI::Vector Mu(locally_owned_dofs, mpi_communicator);

  double sum_l2_norm_sq = 0.0;

  if (rank == 0)
    std::cout << "MC sampling: s=" << cfg->s << " level=" << level
              << " n_samples=" << n_samples << std::endl;

  int next_milestone = 0;
  for (unsigned int kk = 0; kk < n_samples; ++kk)
    {
      int current_percent = (100 * (kk + 1)) / n_samples;
      if (rank == 0 && current_percent >= next_milestone)
        {
          std::cout << "\rProgress: " << next_milestone << "%" << std::flush;
          next_milestone += 10;
        }

      solution = 0;
      rhs      = 0;
      random_generator.get_distributed_random_rhs(dof_handler,
                                                  far_field_constraints,
                                                  rhs);
      problem.solve();

      // ||u||^2_{L^2} = u^T M u
      mass_matrix.vmult(Mu, solution);
      const double l2_norm_sq = solution * Mu;
      sum_l2_norm_sq += l2_norm_sq;
    }

  if (rank == 0)
    std::cout << std::endl;

  const double mc_mean_l2_sq = sum_l2_norm_sq / n_samples;

  // Exact: E[||u||^2_{L^2}] = integral of C(x,x) over Omega
  //   = sigma^2 * |Omega|
  // where sigma^2 = Gamma(nu) / (Gamma(nu+d/2) * (4*pi)^{d/2} * kappa^{2*nu})
  //       nu = 2*s - d/2
  //       |Omega| = pi * R^2 = pi for unit disk (R=1)
  const double kappa = prm->constants.kappa;
  const double s     = prm->fractional_power.value(Point<dim>());
  const double nu    = 2.0 * s - dim / 2.0;
  const double sigma_square =
    gsl_sf_gamma(nu) / (gsl_sf_gamma(nu + dim / 2.0) *
                        pow(4 * numbers::PI, dim / 2.0) * pow(kappa, 2 * nu));
  const double domain_area = numbers::PI; // unit disk R=1
  const double exact_l2_sq = sigma_square * domain_area;

  const double       error = std::abs(mc_mean_l2_sq - exact_l2_sq);
  const unsigned int ndofs = problem.get_n_global_dofs();

  // Restore original refinement
  prm->triangulation_parameters.n_global_refinements = base_ref;

  if (rank == 0)
    {
      std::cout << "s=" << cfg->s << " level=" << level << " ndofs=" << ndofs
                << " mc_mean=" << std::scientific << std::setprecision(8)
                << mc_mean_l2_sq << " exact=" << exact_l2_sq
                << " error=" << error << std::endl;

      // Append to dat file
      std::ofstream out(cfg->dat_file, std::ios::app);
      out << ndofs << " " << std::scientific << std::setprecision(8)
          << mc_mean_l2_sq << " " << exact_l2_sq << " " << error << "\n";
      out.close();
    }
}