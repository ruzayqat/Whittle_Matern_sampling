#include "FractionalVO/mpi_variable_order.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/grid_refinement.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/cell_id_translator.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/solver_minres.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/lac/vector.h>

#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/mg_smoother.h>
#include <deal.II/multigrid/multigrid.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <h2opus/distributed/distributed_error_approximation.h>
#include <h2opus/distributed/distributed_h2opus_handle.h>
#include <h2opus/distributed/distributed_hcompress.h>
#include <h2opus/distributed/distributed_hgemv.h>
#include <h2opus/distributed/distributed_horthog.h>

// Single-node TLR (tile low-rank) module: used by the identity-route log-det
// validation in run_likelihood() (Algorithm 1 factorization primitive).
#include <h2opus/core/h2opus_handle.h>
#include <h2opus/util/kdtree.h>
#include <h2opus/core/tlr/tlr_struct.h>
#include <h2opus/core/tlr/tlr_construct.h>
#include <h2opus/core/tlr/tlr_potrf.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <set>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "FractionalVO/MGSmootherPrimitive.h"
#include "FractionalVO/MGSmootherPrimitive.h"
#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/h2opus_wrappers.h"
#include "FractionalVO/inverse_matrix.h"
#include "FractionalVO/mg_tools.h"
#include "FractionalVO/singular_integral_tools.h"
#include "FractionalVO/variable_kernel.h"
#include <h2opus/distributed/distributed_geometric_construction.cuh>



using namespace dealii;

template <int dim>
MPIVariableOrder<dim>::MPIVariableOrder(
  const std::shared_ptr<TestParameters<dim>> prm)
  : prm(prm)
  , mpi_communicator(MPI_COMM_WORLD)
  , pcout(std::cout, (Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
  , triangulation(mpi_communicator)
  , fe(1)
  , quadrature_formula(prm->quadrature_rules.far_field_degree, false)
  , dof_handler(triangulation)
  , mapping(FE_SimplexP<dim>(1))
  , serial_dof_handler(serial_triangulation)
  , hmatrix(0)
  , timer(mpi_communicator,
          pcout,
          TimerOutput::summary,
          TimerOutput::cpu_and_wall_times)
{
  timer.disable_output();
}

template <int dim>
void
MPIVariableOrder<dim>::make_grid()
{
  pcout << "   make grid ...\n";
  timer.enter_subsection("Make grid");

  if (prm->triangulation_parameters.domain_type == "graded_square" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::generate_gmsh_graded_square(
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  if (prm->triangulation_parameters.domain_type == "graded_disk" &&
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::generate_gmsh_graded_disk_in_square(
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);


  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);

  GridTools::serial_grid_generator<dim>(serial_triangulation, prm);
  H2OpusWrappers::serial_grid_partitioner<dim>(serial_triangulation,
                                               mpi_communicator,
                                               prm,
                                               1);

  std::map<CellId, unsigned int> serial_cell_user_indices;
  for (const auto &cell : serial_triangulation.active_cell_iterators())
    serial_cell_user_indices.emplace(cell->id(), cell->user_index());

  auto grid_generator = [&](Triangulation<dim> &tria_serial) {
    tria_serial.copy_triangulation(this->serial_triangulation);
  };
  auto serial_grid_partitioner = [&](Triangulation<dim> &tria_serial,
                                     const MPI_Comm      mpi_comm,
                                     const unsigned int  group_size) {
    H2OpusWrappers::serial_grid_partitioner<dim>(tria_serial,
                                                 mpi_comm,
                                                 prm,
                                                 group_size);
  };
  auto construction_data = TriangulationDescription::Utilities::
    create_description_from_triangulation_in_groups<dim, dim>(
      grid_generator, serial_grid_partitioner, mpi_communicator, 1);
  if (prm->triangulation_parameters.domain_type == "ellipse")
    {
      auto elliptic_prm =
        dynamic_cast<EllipticProblemParameters<dim> *>(&(*prm));

      const double elliptic_center_x =
        elliptic_prm->ellipse_parameters.center_x;
      const double elliptic_center_y =
        elliptic_prm->ellipse_parameters.center_y;

      const Point<dim> ellipse_center(elliptic_center_x, elliptic_center_y);

      const double major_radii  = elliptic_prm->ellipse_parameters.major_length;
      const double minor_radii  = elliptic_prm->ellipse_parameters.minor_length;
      const double eccentricity = sqrt(1 - pow(minor_radii / major_radii, 2.0));
      const double theta        = elliptic_prm->ellipse_parameters.theta;
      Tensor<1, dim> ellipse_axis;
      ellipse_axis[0] = cos(-theta);
      ellipse_axis[1] = sin(-theta);
      static const EllipticalManifold<dim> ellipse_manifold(ellipse_center,
                                                            ellipse_axis,
                                                            eccentricity);
      triangulation.set_manifold(0, ellipse_manifold);
    }
  triangulation.create_triangulation(construction_data);

  unsigned int n_missing_user_index = 0;
  for (auto cell : triangulation.active_cell_iterators())
    {
      const auto it = serial_cell_user_indices.find(cell->id());
      if (it != serial_cell_user_indices.end())
        cell->recursively_set_user_index(it->second);
      else
        ++n_missing_user_index;
    }

  const unsigned int n_missing_user_index_global =
    Utilities::MPI::sum(n_missing_user_index, mpi_communicator);
  if (n_missing_user_index_global > 0)
    pcout << "Warning: Could not restore user_index for "
          << n_missing_user_index_global << " distributed active cells."
          << std::endl;

  DataOut<dim> data_out;
  data_out.attach_triangulation(triangulation);
  Vector<float> subdomain(triangulation.n_active_cells());
  for (unsigned int i = 0; i < subdomain.size(); ++i)
    subdomain(i) = triangulation.locally_owned_subdomain();
  data_out.add_data_vector(subdomain, "subdomain");

  Vector<float> fractional_power_vec(triangulation.n_active_cells());
  Vector<float> user_index_vec(triangulation.n_active_cells());
  unsigned int  cell_idx = 0;
  for (const auto &cell : triangulation.active_cell_iterators())
    {
      // Use cell center for visualization
      fractional_power_vec(cell_idx) =
        prm->fractional_power_value(cell->user_index(), cell->center());
      user_index_vec(cell_idx) = cell->user_index();
      ++cell_idx;
    }
  data_out.add_data_vector(fractional_power_vec,
                           "fractional_power",
                           DataOut<dim>::type_cell_data);
  data_out.add_data_vector(user_index_vec,
                           "user_index",
                           DataOut<dim>::type_cell_data);

  data_out.build_patches(mapping);
  data_out.write_vtu_with_pvtu_record("./", "mpi_grid", 0, mpi_communicator);
  pcout << "Grid written to file mpi_grid \n";

  timer.leave_subsection();
}

template <int dim>
void
MPIVariableOrder<dim>::setup_system()
{
  pcout << "   setup system ...\n";
  timer.enter_subsection("Setup systems");
  dof_handler.distribute_dofs(fe);
  pcout << "Mesh size                   : "
        << GridTools::maximal_cell_diameter(triangulation, mapping)
        << std::endl;
  pcout << "Number of cells             : "
        << triangulation.n_global_active_cells() << std::endl;
  pcout << "Number of degrees of freedom: " << dof_handler.n_dofs()
        << std::endl;

  locally_owned_dofs    = dof_handler.locally_owned_dofs();
  locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(dof_handler);

  vertex_to_cell_dof_map.resize(locally_relevant_dofs.n_elements());
  std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial())
      {
        cell->get_dof_indices(local_indices);
        for (auto ind : local_indices)
          {
            const unsigned int local_ind =
              locally_relevant_dofs.index_within_set(ind);
            Assert(
              local_ind != numbers::invalid_dof_index,
              ExcMessage(
                "The index is currently outside of the locally relevant index set."));
            vertex_to_cell_dof_map[local_ind].insert(cell);
          }
      }

  near_field_constraints.clear();
  near_field_constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, near_field_constraints);

  near_field_constraints.close();
  DynamicSparsityPattern dsp_nf(locally_relevant_dofs);
  for (auto &cell_i : dof_handler.active_cell_iterators())
    if (cell_i->is_locally_owned() && cell_i->material_id() != 1)
      {
        std::set<typename DoFHandler<dim>::active_cell_iterator>
                                             level_one_patch_iterators;
        const unsigned int                   n_dofs_per_cell = fe.dofs_per_cell;
        std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);
        cell_i->get_dof_indices(dof_indices);
        for (const auto ind : dof_indices)
          {
            auto vertex_patch =
              vertex_to_cell_dof_map[locally_relevant_dofs.index_within_set(
                ind)];
            level_one_patch_iterators.insert(vertex_patch.begin(),
                                             vertex_patch.end());
          }
        std::set<unsigned int> patch_dof_index_set;
        for (const auto &cell_j : level_one_patch_iterators)
          {
            cell_j->get_dof_indices(dof_indices);
            patch_dof_index_set.insert(dof_indices.begin(), dof_indices.end());
          }
        std::vector<unsigned int> patch_dof_indices(patch_dof_index_set.begin(),
                                                    patch_dof_index_set.end());
        near_field_constraints.add_entries_local_to_global(patch_dof_indices,
                                                           dsp_nf,
                                                           false);
      }
  SparsityTools::distribute_sparsity_pattern(dsp_nf,
                                             locally_owned_dofs,
                                             mpi_communicator,
                                             locally_relevant_dofs);
  // near_field_matrix.reinit(locally_owned_dofs,
  //                         locally_owned_dofs,
  //                         dsp_nf,
  //                         mpi_communicator);

  far_field_constraints.clear();
  far_field_constraints.reinit(locally_owned_dofs, locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, far_field_constraints);
  VectorTools::interpolate_boundary_values(dof_handler,
                                           0,
                                           Functions::ZeroFunction<dim>(),
                                           far_field_constraints);
  // Exterior (material_id == 1) DoFs are constrained to zero.  Visit ghost
  // cells as well as locally owned ones: a DoF on the interior/exterior
  // interface may belong to an exterior cell owned by another rank, and
  // constraints must be identical on every rank that sees the DoF.  With many
  // ranks and few cells per rank this otherwise yields rank-dependent
  // constraints (wrong transfers and assembly near the interface).
  for (auto cell : dof_handler.active_cell_iterators())
    if (!cell->is_artificial() && cell->material_id() == 1)
      {
        std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
        cell->get_dof_indices(dof_indices);
        for (auto ind : dof_indices)
          if (locally_relevant_dofs.is_element(ind) &&
              !far_field_constraints.is_constrained(ind))
            {
              far_field_constraints.add_line(ind);
              far_field_constraints.set_inhomogeneity(ind, 0);
            }
      }
  far_field_constraints.close();
  DynamicSparsityPattern ff_dsp(locally_relevant_dofs);

  DoFTools::make_sparsity_pattern(dof_handler,
                                  ff_dsp,
                                  far_field_constraints,
                                  false);
  SparsityTools::distribute_sparsity_pattern(ff_dsp,
                                             dof_handler.locally_owned_dofs(),
                                             mpi_communicator,
                                             locally_relevant_dofs);
  far_field_constraints.condense(dsp_nf);
  far_field_constraints.condense(ff_dsp);
  near_field_matrix.reinit(locally_owned_dofs,
                           locally_owned_dofs,
                           dsp_nf,
                           mpi_communicator);
  far_field_matrix.reinit(locally_owned_dofs,
                          locally_owned_dofs,
                          ff_dsp,
                          mpi_communicator);
  if (prm->triangulation_parameters.nonlocal_boundary_condition == false)
    complement_matrix.reinit(locally_owned_dofs,
                             locally_owned_dofs,
                             ff_dsp,
                             mpi_communicator);


  solution.reinit(locally_owned_dofs);
  rhs.reinit(locally_owned_dofs);
  // vertex_to_dof_map.resize(dof_handler.n_dofs());

  TrilinosWrappers::MPI::Vector distributed_dof_to_vertex_map(
    locally_owned_dofs, mpi_communicator);
  serial_parallel_cell_index_map.resize(serial_triangulation.n_active_cells(),
                                        numbers::invalid_unsigned_int);


  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  unsigned int       cell_count = 0;
  serial_dof_handler.distribute_dofs(fe);
  unsigned int n_active_cells = serial_triangulation.n_active_cells();
  std::vector<typename DoFHandler<dim>::active_cell_iterator> cell_order(
    n_active_cells);
  unsigned int order_cell_count         = 0;
  unsigned int order_reverse_cell_count = n_active_cells - 1;
  for (const auto &cell : serial_dof_handler.active_cell_iterators())
    if (cell->center()[0] < 0)
      cell_order[order_cell_count++] = cell;
    else
      cell_order[order_reverse_cell_count--] = cell;
  DoFRenumbering::cell_wise(serial_dof_handler, cell_order);



  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);

  for (auto cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
        cell->get_dof_indices(dof_indices);
        for (auto cell_serial : serial_dof_handler.active_cell_iterators())
          if (cell_serial->subdomain_id() == rank &&
              cell_serial->center().distance(cell->center()) < 1e-4)
            {
              for (const auto i : cell->vertex_indices())
                for (const auto j : cell_serial->vertex_indices())
                  if (cell->vertex(i).distance(cell_serial->vertex(j)) < 1e-4)
                    {
                      distributed_dof_to_vertex_map[dof_indices[i]] =
                        (double)cell_serial->vertex_index(j);
                    }
              serial_parallel_cell_index_map[cell_serial
                                               ->global_active_cell_index()] =
                cell_count;

              cell_count++;
              break;
            }
      }

  serial_cell_subdomain_ids.resize(serial_triangulation.n_active_cells());
  for (const auto &cell : serial_triangulation.active_cell_iterators())
    serial_cell_subdomain_ids[cell->global_active_cell_index()] =
      cell->subdomain_id();

  distributed_dof_to_vertex_map.compress(VectorOperation::insert);
  TrilinosWrappers::MPI::Vector relevant_dof_to_vertex_map(
    locally_owned_dofs, locally_relevant_dofs, mpi_communicator);

  relevant_dof_to_vertex_map = distributed_dof_to_vertex_map;
  for (unsigned int i = 0; i < locally_relevant_dofs.n_elements(); ++i)
    {
      unsigned int dof = locally_relevant_dofs.nth_index_in_set(i);
      unsigned int ind = (unsigned int)relevant_dof_to_vertex_map[dof];
      v_to_d_map.insert({ind, dof});
    }

  // Vector<double> map_vector(distributed_dof_to_vertex_map);
  // for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
  //   {
  //     unsigned int ind       = (unsigned int)map_vector[i];
  //     vertex_to_dof_map[ind] = i;
  //   }

  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);
  timer.leave_subsection();
}


template <int dim>
void
MPIVariableOrder<dim>::near_field_assemble_system_one_cell(
  const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
  FDAssembler::CellAssemblingScratchData<dim>                  &scratch,
  FDAssembler::PerTaskData<dim>                                &task)
{
  Assert(!cell_j->is_artificial(), ExcMessage("Cell j is artificial."));

  task.local_matrix = 0;
  if (scratch.cell_i->global_active_cell_index() >
      cell_j->global_active_cell_index())
    return;

  if (scratch.cell_i->material_id() == 1 && cell_j->material_id() == 1)
    return;

  const auto &cell_i = scratch.cell_i;
  const auto  shared_vertices =
    GridTools::get_shared_vertices<dim>(cell_i, cell_j);
  if (shared_vertices.size() == 0)
    {
      return;
    }
  else if (shared_vertices.size() == 1)
    {
      FDAssembler::VertexAssemblingScratchData<dim> scratch(
        prm,
        std::get<0>(shared_vertices[0]),
        std::get<1>(shared_vertices[0]),
        std::get<2>(shared_vertices[0]));
      FDAssembler::vertex_shared_cells_assembler<dim>(cell_i,
                                                      cell_j,
                                                      scratch,
                                                      task);
    }
  else if (shared_vertices.size() == 2)
    {
      auto com_global_index = std::make_pair(std::get<0>(shared_vertices[0]),
                                             std::get<0>(shared_vertices[1]));
      unsigned int non_com_local_index_i =
        3 - std::get<1>(shared_vertices[0]) - std::get<1>(shared_vertices[1]);
      unsigned int non_com_local_index_j =
        3 - std::get<2>(shared_vertices[0]) - std::get<2>(shared_vertices[1]);

      FDAssembler::FaceAssemblingScratchData<dim> scratch(
        prm, com_global_index, non_com_local_index_i, non_com_local_index_j);
      FDAssembler::edge_shared_cells_assembler<dim>(cell_i,
                                                    cell_j,
                                                    scratch,
                                                    task);
    }
  else if (shared_vertices.size() == 3)
    {
      DesingularizedVariableKernel<dim> kernel(prm);
      FDAssembler::kernel_depended_identical_patch_assembler<dim>(kernel,
                                                                  cell_i,
                                                                  scratch,
                                                                  task);
    }
  else
    {
      Assert(false,
             ExcMessage("Vertex-sharing check reaches an impossible case."));
    }
}

template <int dim>
void
MPIVariableOrder<dim>::near_field_copy_local_to_global(
  const FDAssembler::PerTaskData<dim> &task)
{
  if (task.local_matrix.linfty_norm() < 1e-11)
    return;
  const unsigned int size = task.dof_indices.size();

  FullMatrix<double> local_matrix(size, size);
  for (unsigned int i = 0; i < size; ++i)
    for (unsigned int j = 0; j < size; ++j)
      local_matrix(i, j) = 2 * task.local_matrix(i, j);
  near_field_matrix.add(task.dof_indices, local_matrix);
}


template <int dim>
void
MPIVariableOrder<dim>::assemble_system()
{
  // Weighted (density) mass matrix, near-field Duffy matrix and far-field H2
  // coupling matrix.  The density and the H2 coupling are computed with the
  // distributed H2OPUS matrices; the TLR likelihood (tlr_likelihood.cc) can
  // replace both by direct region-aware quadrature and call the two other
  // pieces separately.
  const std::vector<double> quad_values = mpi_compute_density_values();
  assemble_far_field_mass(quad_values);
  assemble_near_field();
  assemble_far_field_hmatrix();
}


template <int dim>
void
MPIVariableOrder<dim>::assemble_far_field_mass(
  const std::vector<double> &quad_values)
{
  pcout << "   assemble far-field mass matrix ..\n";
  timer.enter_subsection("Assemble far-field mass matrix");

  FEValues<dim> fe_values(mapping,
                          fe,
                          quadrature_formula,
                          update_values | update_JxW_values |
                            update_quadrature_points);
  unsigned int  n_dofs_per_cell = fe.dofs_per_cell;
  far_field_matrix              = 0;
  FullMatrix<double> local_mass(n_dofs_per_cell, n_dofs_per_cell);
  unsigned int       quad_count = 0;
  for (auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        if (cell->material_id() == 1)
          {
            quad_count += quadrature_formula.size();
          }
        else
          {
            fe_values.reinit(cell);
            local_mass = 0;

            for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
              {
                const double JxW    = fe_values.JxW(q);
                const double weight = quad_values[quad_count + q];

                const double kappa =
                  prm->kappa_value(cell->user_index(),
                                   fe_values.quadrature_point(q));
                const double power =
                  prm->fractional_power_value(cell->user_index(),
                                              fe_values.quadrature_point(q));

                for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
                  {
                    const double u = fe_values.shape_value(i, q);
                    for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                      {
                        const double v = fe_values.shape_value(j, q);

                        local_mass(i, j) +=
                          u * v * (weight + 0.5 * std::pow(kappa, 2 * power)) *
                          JxW;
                      }
                  }
              }
            quad_count += quadrature_formula.size();

            std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);
            cell->get_dof_indices(dof_indices);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              if (!far_field_constraints.is_constrained(dof_indices[i]))
                for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                  if (!far_field_constraints.is_constrained(dof_indices[j]))
                    {
                      far_field_matrix.add(dof_indices[i],
                                           dof_indices[j],
                                           local_mass(i, j));
                      far_field_matrix.add(dof_indices[j],
                                           dof_indices[i],
                                           local_mass(i, j));
                    }
          }
      }
  far_field_matrix.compress(VectorOperation::add);
  timer.leave_subsection();
}


template <int dim>
void
MPIVariableOrder<dim>::assemble_near_field()
{
  const unsigned int n_dofs_per_cell = fe.dofs_per_cell;
  pcout << "   assemble near-field matrix ...\n";
  timer.enter_subsection("Assemble near-field sparse matrix.");
  // Assemble the near field matrix
  near_field_matrix = 0;

  VariableKernelFD<dim> kernel(prm);

  FullMatrix<double> local_system_xy(n_dofs_per_cell, n_dofs_per_cell);
  FullMatrix<double> local_system_yx(n_dofs_per_cell, n_dofs_per_cell);
  FullMatrix<double> local_system_xx(n_dofs_per_cell, n_dofs_per_cell);
  FullMatrix<double> local_system_yy(n_dofs_per_cell, n_dofs_per_cell);


  std::vector<types::global_dof_index> local_dofs_left(n_dofs_per_cell);
  std::vector<types::global_dof_index> local_dofs_right(n_dofs_per_cell);

  std::array<unsigned int, 2 * dim> q_order;
  for (unsigned int i = 0; i < 2 * dim; ++i)
    q_order[i] = prm->quadrature_rules.near_field_degree_for_eta;
  q_order[0] = prm->quadrature_rules.near_field_degree_for_xi;

  const auto duffy_quad =
    SingularIntegralTools::get_duffy_quadrature_collection<dim>(
      q_order, prm->fractional_order_parameters.max_order);

  hp::FECollection<dim>      fe_collection(fe);
  hp::MappingCollection<dim> mapping_collection(mapping);
  hp::FEValues<dim>          hp_fe_v_left(mapping_collection,
                                 fe_collection,
                                 duffy_quad.first,
                                 update_values | update_quadrature_points |
                                   update_JxW_values);
  hp::FEValues<dim>          hp_fe_v_right(mapping_collection,
                                  fe_collection,
                                  duffy_quad.second,
                                  update_values | update_quadrature_points |
                                    update_JxW_values);
  const UpdateFlags          update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  // Local-order mode (prm->local_duffy_order): the graded Duffy rules of a
  // vertex- or edge-adjacent pair use the order of the kernel singularity at
  // the shared vertex/edge, beta = (s(T) + s(T'))/2; one quadrature
  // collection per distinct beta (rounded to 1e-6) is built on demand.
  std::map<long long,
           std::pair<std::unique_ptr<hp::FEValues<dim>>,
                     std::unique_ptr<hp::FEValues<dim>>>>
    local_duffy;
  auto duffy_for = [&](const double beta) {
    const long long key = std::llround(beta * 1e6);
    auto            it  = local_duffy.find(key);
    if (it == local_duffy.end())
      {
        const auto q =
          SingularIntegralTools::get_duffy_quadrature_collection<dim>(
            q_order, key * 1e-6);
        auto l = std::make_unique<hp::FEValues<dim>>(mapping_collection,
                                                     fe_collection,
                                                     q.first,
                                                     update_flags);
        auto r = std::make_unique<hp::FEValues<dim>>(mapping_collection,
                                                     fe_collection,
                                                     q.second,
                                                     update_flags);
        it = local_duffy.emplace(key, std::make_pair(std::move(l), std::move(r)))
               .first;
      }
    return std::make_pair(it->second.first.get(), it->second.second.get());
  };
  for (auto cell_left : dof_handler.active_cell_iterators())
    if (cell_left->is_locally_owned() && cell_left->material_id() != 1)
      {
        std::set<typename DoFHandler<dim>::active_cell_iterator>
          level_one_patch_iterators;
        cell_left->get_dof_indices(local_dofs_left);
        for (const auto ind : local_dofs_left)
          {
            auto vertex_patch =
              vertex_to_cell_dof_map[locally_relevant_dofs.index_within_set(
                ind)];
            level_one_patch_iterators.insert(vertex_patch.begin(),
                                             vertex_patch.end());
          }

        for (const auto &cell_right : level_one_patch_iterators)
          if (cell_right->material_id() != 1)
            {
              const auto shared_vertices =
                GridTools::get_shared_vertices<dim>(cell_left, cell_right);
              if (shared_vertices.size() == 3)
                {
                  FDAssembler::CellAssemblingScratchData<dim> scratch(
                    prm,
                    mapping,
                    fe,
                    quadrature_formula,
                    update_flags,
                    cell_left);
                  FDAssembler::PerTaskData<dim> task(6);
                  near_field_assemble_system_one_cell(cell_right,
                                                      scratch,
                                                      task);
                  near_field_copy_local_to_global(task);
                  continue;
                }

              cell_right->get_dof_indices(local_dofs_right);
              const unsigned int quad_index =
                SingularIntegralTools::get_quadrature_collection_index<dim>(
                  cell_left, cell_right);

              hp::FEValues<dim> *fv_left  = &hp_fe_v_left;
              hp::FEValues<dim> *fv_right = &hp_fe_v_right;
              if (prm->local_duffy_order)
                {
                  const double s_l = prm->fractional_power_value(
                    cell_left->user_index(), cell_left->center());
                  const double s_r = prm->fractional_power_value(
                    cell_right->user_index(), cell_right->center());
                  const auto fv =
                    duffy_for(std::min(0.5 * (s_l + s_r), 1.0 - 1e-6));
                  fv_left  = fv.first;
                  fv_right = fv.second;
                }
              fv_left->reinit(cell_left, quad_index, 0, 0);
              fv_right->reinit(cell_right, quad_index, 0, 0);

              const auto &fe_v_left  = fv_left->get_present_fe_values();
              const auto &fe_v_right = fv_right->get_present_fe_values();

              const std::vector<Point<dim>> &right_q_points =
                fe_v_right.get_quadrature_points();
              const std::vector<Point<dim>> &left_q_points =
                fe_v_left.get_quadrature_points();

              unsigned int n_q_points = right_q_points.size();

              local_system_xx = 0;
              local_system_yy = 0;
              local_system_xy = 0;
              local_system_yx = 0;

              for (unsigned int q = 0; q < n_q_points; ++q)
                {
                  const double JxW = fe_v_left.JxW(q) * fe_v_right.JxW(q);
                  const double distance =
                    left_q_points[q].distance(right_q_points[q]);
                  const double kernel_value =
                    kernel.kernel_value(left_q_points[q],
                                        right_q_points[q],
                                        cell_left->user_index(),
                                        cell_right->user_index());

                  const double weighted_kernel = kernel_value * JxW;
                  if (!std::isfinite(JxW) || !std::isfinite(kernel_value) ||
                      !std::isfinite(weighted_kernel))
                    {
                      std::cout
                        << "[near-field non-finite] rank="
                        << Utilities::MPI::this_mpi_process(mpi_communicator)
                        << " left_cell="
                        << cell_left->global_active_cell_index()
                        << " right_cell="
                        << cell_right->global_active_cell_index()
                        << " quad_index=" << quad_index << " q=" << q
                        << " left_user_index=" << cell_left->user_index()
                        << " right_user_index=" << cell_right->user_index()
                        << " left_JxW=" << fe_v_left.JxW(q)
                        << " right_JxW=" << fe_v_right.JxW(q) << " JxW=" << JxW
                        << " distance=" << distance
                        << " kernel_value=" << kernel_value << std::endl;
                    }
                  AssertIsFinite(JxW);
                  AssertIsFinite(kernel_value);
                  AssertIsFinite(weighted_kernel);

                  // contributions from the left triangle
                  for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
                    {
                      const double phi_i_x = fe_v_left.shape_value(i, q);
                      const double phi_i_y = fe_v_right.shape_value(i, q);
                      for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                        {
                          const double phi_j_x = fe_v_left.shape_value(j, q);
                          const double phi_j_y = fe_v_right.shape_value(j, q);
                          local_system_xx(i, j) +=
                            (phi_i_x * phi_j_x) * kernel_value * JxW;

                          local_system_yy(i, j) +=
                            (phi_i_y * phi_j_y) * kernel_value * JxW;
                        }
                    }

                  for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
                    {
                      const double phi_i_x = fe_v_left.shape_value(i, q);
                      for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                        {
                          const double phi_j_y = fe_v_right.shape_value(j, q);

                          local_system_xy(i, j) +=
                            -(phi_i_x * phi_j_y) * kernel_value * JxW;

                          local_system_yx(j, i) +=
                            -(phi_i_x * phi_j_y) * kernel_value * JxW;
                        }
                    }
                }
              near_field_constraints.distribute_local_to_global(
                local_system_xx, local_dofs_left, near_field_matrix);
              near_field_constraints.distribute_local_to_global(
                local_system_yy, local_dofs_right, near_field_matrix);
              near_field_constraints.distribute_local_to_global(
                local_system_xy,
                local_dofs_left,
                local_dofs_right,
                near_field_matrix);
              near_field_constraints.distribute_local_to_global(
                local_system_yx,
                local_dofs_right,
                local_dofs_left,
                near_field_matrix);
            }
      }

  near_field_matrix.compress(VectorOperation::add);
  pcout << "NEAR FIELD NORM: " << near_field_matrix.frobenius_norm()
        << std::endl;

  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  // MPI_Barrier(mpi_communicator);
  timer.leave_subsection();
}


template <int dim>
bool
MPIVariableOrder<dim>::region_aware_h2()
{
  const char *e = std::getenv("H2_REGION_TREE");
  return e == nullptr || std::string(e) != "0";
}


namespace
{
  // Number of kd-tree levels that define the MPI branches (log2 of the number
  // of ranks, a power of 2, checked by serial_grid_partitioner).
  int
  mpi_partition_levels(const MPI_Comm comm)
  {
    const unsigned int n = Utilities::MPI::n_mpi_processes(comm);
    int                l = 0;
    while ((1u << l) < n)
      ++l;
    return l;
  }

  // Leaf statistics and mixed-region nodes of a region-aware tree (rank 0).
  void
  print_region_tree_info(ConditionalOStream                       &pcout,
                         const std::string                        &name,
                         TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                         const std::vector<int>                   &node_region,
                         const std::vector<int>                   &point_region)
  {
    const int depth = kdtree.getDepth();
    int       lmin = std::numeric_limits<int>::max(), lmax = 0;
    for (int node = kdtree.getLevelNodeStartIndex(depth - 1);
         node < kdtree.getLevelNodeEndIndex(depth - 1);
         ++node)
      {
        lmin = std::min(lmin, kdtree.getNodeSize(node));
        lmax = std::max(lmax, kdtree.getNodeSize(node));
      }
    std::set<int> regions(point_region.begin(), point_region.end());
    pcout << "   " << name << ": region-aware cluster tree, "
          << kdtree.getDataSet()->getDataSetSize() << " points of "
          << regions.size() << " regions, depth " << depth << ", "
          << kdtree.getLevelSize(depth - 1) << " leaves of " << lmin << " to "
          << lmax << " points; mixed-region nodes per level:";
    for (int level = 0; level < depth; ++level)
      {
        int mixed = 0;
        for (int node = kdtree.getLevelNodeStartIndex(level);
             node < kdtree.getLevelNodeEndIndex(level);
             ++node)
          mixed += (node_region[node] < 0);
        pcout << " " << mixed;
      }
    pcout << std::endl;
  }
} // namespace


template <int dim>
void
MPIVariableOrder<dim>::assemble_far_field_hmatrix()
{
  // Now we assemble the far-field coupling matrix.
  pcout << "   assemble far-field coupling hmatrix ...\n";
  timer.enter_subsection("Assemble far-field coupling Hmatrix.");

  MPI_Barrier(mpi_communicator);
  const double t_start      = MPI_Wtime();
  double       t_tree       = t_start;
  unsigned int n_active_dofs = serial_triangulation.n_vertices();
  H2OpusWrappers::PointCloud<dim> point_cloud(serial_triangulation,
                                              n_active_dofs);

  TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
    &point_cloud, prm->hmatrix_parameters.leaf_size);
  kdtree.buildKDtreeMedianSplit();

  pcout << "KDtree Info:\n";
  pcout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
  pcout << "    Dimension: " << kdtree.getDim() << std::endl;
  pcout << "    Depth:     " << kdtree.getDepth() << std::endl;
  pcout << "    Level:    ";
  for (int level = 0; level < kdtree.getDepth(); ++level)
    pcout << " " << kdtree.getLevelSize(level);
  pcout << std::endl;

  VariableFD<dim>           generator(serial_dof_handler, quadrature_formula, prm);
  distributedH2OpusHandle_t handle;
  h2opusCreateDistributedHandle(&handle);

  if (region_aware_h2())
    {
      // Region-aware coupling: the H2 points are the pieces (vertex, region)
      // of the P1 basis functions (phi_v restricted to the interior cells of
      // one user index), so that every point has one region.  The pieces of
      // a vertex follow it into the node of the level of the MPI branches of
      // the vertex kd-tree above (the tree of the grid partitioner), so the
      // rows of every rank are those of the vertex H2 matrix; below that level
      // the tree separates the regions (RegionClusterTree).
      H2OpusWrappers::VertexPieceCloud<dim> pieces(serial_triangulation);
      const int  levels = mpi_partition_levels(mpi_communicator);
      const auto vertex_groups =
        H2OpusWrappers::get_kdtree_level_groups(kdtree, levels);
      std::vector<int> group_of_vertex(serial_triangulation.n_vertices(), -1);
      for (size_t g = 0; g < vertex_groups.size(); ++g)
        for (const int v : vertex_groups[g])
          group_of_vertex[v] = g;
      std::vector<std::vector<int>> groups(vertex_groups.size());
      for (size_t p = 0; p < pieces.getDataSetSize(); ++p)
        groups[group_of_vertex[pieces.piece_vertex[p]]].push_back(p);

      H2OpusWrappers::RegionClusterTree tree =
        H2OpusWrappers::build_region_cluster_tree(
          pieces,
          pieces.piece_region,
          groups,
          prm->hmatrix_parameters.leaf_size);
      TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> piece_tree(
        &pieces, prm->hmatrix_parameters.leaf_size);
      H2OpusWrappers::build_region_kdtree(piece_tree,
                                          tree,
                                          pieces.piece_region);
      H2OpusWrappers::extend_bounding_boxes_by_piece_cells<dim>(piece_tree,
                                                                pieces);
      {
        // leaves of empty pieces (exterior vertices) may be degenerate boxes
        double diam = 0;
        for (int d = 0; d < dim; ++d)
          {
            double lo, hi;
            piece_tree.getBoundingBoxComponent(0, d, lo, hi);
            diam = std::max(diam, hi - lo);
          }
        H2OpusWrappers::inflate_degenerate_bounding_boxes(piece_tree,
                                                          1e-6 * diam);
      }
      {
        std::vector<unsigned int> n_pieces(serial_triangulation.n_vertices(),
                                           0);
        for (const auto v : pieces.piece_vertex)
          n_pieces[v]++;
        const auto n_split = std::count_if(n_pieces.begin(),
                                           n_pieces.end(),
                                           [](const unsigned int c) {
                                             return c > 1;
                                           });
        pcout << "   far-field coupling: " << pieces.getDataSetSize()
              << " vertex pieces (" << n_split
              << " vertices on region interfaces)" << std::endl;
      }
      print_region_tree_info(pcout,
                             "far-field coupling",
                             piece_tree,
                             tree.node_region,
                             pieces.piece_region);
      t_tree = MPI_Wtime();

      // low-rank blocks only where the coupling matrix (rank^2 entries) is
      // smaller than the dense block (rank^2 / 4 builds the c8 coupling twice
      // as fast, but needs ~35% more memory and its products are ~40% slower)
      H2OpusWrappers::RegionBoxEdgeAdmissibility admissibility(
        prm->hmatrix_parameters.eta,
        tree.node_region,
        std::pow((double)prm->hmatrix_parameters.n_slices, 2 * dim));
      using EntryGen =
        H2OpusWrappers::BoxEntryPieceGenerator<VariableFD<dim>, dim>;
      EntryGen entry_generator(generator, pieces, tree.node_region);

      hmatrix.n = pieces.getDataSetSize();
      buildDistributedBasisTreeStructure(hmatrix.basis_tree,
                                         piece_tree,
                                         prm->hmatrix_parameters.n_slices,
                                         handle);
      generateDistributedBasisTreeEntries<EntryGen>(
        hmatrix.basis_tree,
        piece_tree,
        entry_generator,
        prm->hmatrix_parameters.n_slices,
        handle);
      BasisTree complete_tree;
      complete_tree.generateStructureFromKDTree(piece_tree,
                                                0,
                                                true,
                                                piece_tree.getDepth());
      buildDistributedHNodeTreeStructure(piece_tree,
                                         admissibility,
                                         hmatrix.hnodes,
                                         hmatrix.basis_tree,
                                         complete_tree,
                                         piece_tree.getLeafSize(),
                                         handle);
      generateDistributedHNodeTreeEntries<EntryGen>(
        entry_generator,
        hmatrix.hnodes,
        hmatrix.basis_tree,
        piece_tree,
        complete_tree,
        prm->hmatrix_parameters.n_slices,
        handle);
      generateCompressedBasisTreeStructure(hmatrix, complete_tree, handle);
      hmatrix_point_vertex = pieces.piece_vertex;
    }
  else
    {
      H2OpusBoxEdgeAdmissibility admissibility(prm->hmatrix_parameters.eta);

      H2OpusWrappers::extend_node_bounding_boxes_by_patches<dim>(
        kdtree, generator.get_vertex_to_cell_map());

      // Make sure the leaf size makes sense
      hmatrix.n = point_cloud.getDataSetSize();
      if (prm->hmatrix_parameters.leaf_size >= hmatrix.n)
        prm->hmatrix_parameters.leaf_size = hmatrix.n;
      t_tree = MPI_Wtime();

      buildDistributedBasisTreeStructure(hmatrix.basis_tree,
                                         kdtree,
                                         prm->hmatrix_parameters.n_slices,
                                         handle);
      std::vector<int> level_slices(kdtree.getDepth(),
                                    prm->hmatrix_parameters.n_slices);
      H2OpusWrappers::BoxEntryFEMGenerator<VariableFD<dim>, dim>
        entry_generator(serial_dof_handler, generator);
      generateDistributedBasisTreeEntries<
        H2OpusWrappers::BoxEntryFEMGenerator<VariableFD<dim>, dim>>(
        hmatrix.basis_tree,
        kdtree,
        entry_generator,
        prm->hmatrix_parameters.n_slices,
        handle);
      // serial_dof_handler.clear();


      BasisTree complete_tree;
      complete_tree.generateStructureFromKDTree(kdtree,
                                                0,
                                                true,
                                                kdtree.getDepth());
      buildDistributedHNodeTreeStructure(kdtree,
                                         admissibility,
                                         hmatrix.hnodes,
                                         hmatrix.basis_tree,
                                         complete_tree,
                                         prm->hmatrix_parameters.leaf_size,
                                         handle);
      generateDistributedHNodeTreeEntries<
        H2OpusWrappers::BoxEntryFEMGenerator<VariableFD<dim>, dim>>(
        entry_generator,
        hmatrix.hnodes,
        hmatrix.basis_tree,
        kdtree,
        complete_tree,
        prm->hmatrix_parameters.n_slices,
        handle);

      generateCompressedBasisTreeStructure(hmatrix, complete_tree, handle);
      // the vertex cloud contains all vertices in their natural order
      hmatrix_point_vertex.resize(n_active_dofs);
      for (unsigned int v = 0; v < n_active_dofs; ++v)
        hmatrix_point_vertex[v] = point_cloud.get_active_index(v);
    }


  if (prm->triangulation_parameters.domain_type == "graded_rectangle" &&
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);
  const double t_end = MPI_Wtime();
  pcout << "Hmatrix constructed in " << t_end - t_start << "s (tree "
        << t_tree - t_start << " s, entries " << t_end - t_tree << " s, "
        << (region_aware_h2() ? "region-aware" : "global kernel") << ")"
        << std::endl;

  double mem[3];
  mem[0] = hmatrix.getLocalDenseMemoryUsage();
  mem[1] = hmatrix.getLocalLowRankMemoryUsage();
  mem[2] = hmatrix.getLocalMemoryUsage();
  mpiErrchk(MPI_Allreduce(
    MPI_IN_PLACE, mem, 3, MPI_DOUBLE_PRECISION, MPI_SUM, mpi_communicator));
  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {
      printf(
        "Hmatrix memory usage before compression: %g (dense) %g (low rank) %g GB (total)\n",
        mem[0],
        mem[1],
        mem[2]);
    }
  if (compute_hmatrix_norms)
    {
      H2Opus_Real hmatrix_norm =
        distributed_hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(hmatrix,
                                                                 20,
                                                                 handle);
      pcout << "HMATRIX NORM: " << hmatrix_norm << std::endl;
    }
  h2opusDestroyDistributedHandle(handle);


  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);

  // // Compress matrix
  // distributed_horthog(hmatrix, handle);
  // distributed_hcompress(hmatrix, 1e-4 * hmatrix_norm, handle);

  // double c_mem[4];
  // c_mem[0] = hmatrix.getLocalDenseMemoryUsage();
  // c_mem[1] = hmatrix.getLocalLowRankMemoryUsage();
  // c_mem[2] = hmatrix.getLocalMemoryUsage();
  // c_mem[3] = hmatrix.getLocalLowRankMemoryUsage();
  // mpiErrchk(MPI_Allreduce(
  //   MPI_IN_PLACE, c_mem, 4, MPI_DOUBLE_PRECISION, MPI_SUM,
  //   mpi_communicator));
  // pcout << "Hmatrix memory usage  after compression: " << c_mem[0]
  //       << " (dense) " << c_mem[1] << " (low rank) " << c_mem[2]
  //       << " GB (total)" << std::endl;
  // H2Opus_Real c_hmatrix_norm =
  //   distributed_hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(hmatrix,
  //                                                            20,
  //                                                            handle);
  // pcout << "COMPRESSED HMATRIX NORM: " << c_hmatrix_norm << std::endl;
  timer.leave_subsection();
}


template <int dim>
std::vector<double>
MPIVariableOrder<dim>::mpi_compute_density_values()
{
  unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  // H-matrix for quadrature points

  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);

  MPI_Comm subcommunicator;

  MPI_Comm_split_type(MPI_COMM_WORLD,
                      MPI_COMM_TYPE_SHARED,
                      rank,
                      MPI_INFO_NULL,
                      &subcommunicator);
  MPI_Win win;
  double *quad_points_and_weights;

  MPI_Info     info = MPI_INFO_NULL;
  unsigned int n_quad_points =
    serial_triangulation.n_active_cells() * quadrature_formula.size();
  int shared_data_size = (dim + 1) * n_quad_points;
  // quad_points_and_weights = (double *)malloc(shared_data_size *
  // sizeof(double));

  unsigned int s_rank = Utilities::MPI::this_mpi_process(subcommunicator);

  if (s_rank == 0)
    {
      MPI_Aint shared_size = shared_data_size * sizeof(double);
      int      share_allocate_status =
        MPI_Win_allocate_shared(shared_size,
                                sizeof(double),
                                info,
                                subcommunicator,
                                &quad_points_and_weights,
                                &win);
      AssertThrowMPI(share_allocate_status);
    }
  else
    {
      int share_allocate_status =
        MPI_Win_allocate_shared(0,
                                sizeof(double),
                                info,
                                subcommunicator,
                                &quad_points_and_weights,
                                &win);
      AssertThrowMPI(share_allocate_status);
      int      disp_unit    = 0;
      MPI_Aint ssize        = 0;
      int      share_status = MPI_Win_shared_query(
        win, 0, &ssize, &disp_unit, &quad_points_and_weights);
      AssertThrowMPI(share_status);
    }
  MPI_Barrier(MPI_COMM_WORLD);
  if (s_rank == 0)
    {
      MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, MPI_MODE_NOCHECK, win);
      unsigned int  cell_counter = 0;
      unsigned int  step_size    = quadrature_formula.size() * (dim + 1);
      FEValues<dim> fev(mapping,
                        fe,
                        quadrature_formula,
                        update_quadrature_points | update_JxW_values);
      for (const auto &cell : serial_triangulation.active_cell_iterators())
        {
          // if (cell->subdomain_id() == rank) // how to fill this vector in
          // parallel?
          {
            fev.reinit(cell);
            unsigned int item_counter = 0;
            for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
              {
                const auto   qp     = fev.quadrature_point(q);
                const double weight = fev.JxW(q);
                for (unsigned int d = 0; d < dim; ++d)
                  quad_points_and_weights[cell_counter + item_counter + d] =
                    qp[d];
                quad_points_and_weights[cell_counter + item_counter + dim] =
                  weight;
                item_counter += dim + 1;
              }
          }
          cell_counter += step_size;
        }
      MPI_Win_unlock(0, win);
    }
  MPI_Barrier(MPI_COMM_WORLD);


  const double                                    t_start = MPI_Wtime();
  double                                          t_tree  = t_start;
  H2OpusWrappers::SharedQuadraturePointCloud<dim> point_cloud(
    quad_points_and_weights,
    n_quad_points,
    quadrature_formula.size(),
    serial_triangulation);

  const unsigned int n_points = point_cloud.getDataSetSize();
  TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
    &point_cloud, prm->fmm_parameters.n_bodies_per_leaf);

  // Region-aware density (default): the cluster tree separates the regions
  // (user indices of the cells of the quadrature points) below the levels of
  // the MPI branches, admissible blocks join single-region clusters only, and
  // their coupling matrices use the kernel of the region pair.
  const bool                        region_aware = region_aware_h2();
  H2OpusWrappers::RegionClusterTree region_tree;
  std::vector<int>                  point_region;
  if (region_aware)
    {
      point_region.resize(n_quad_points);
      unsigned int c = 0;
      for (const auto &cell : serial_triangulation.active_cell_iterators())
        {
          for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
            point_region[c * quadrature_formula.size() + q] =
              cell->user_index();
          ++c;
        }
      // The level of the MPI branches must exist in the median tree: a small
      // problem on many ranks gets smaller leaves there (the region tree below
      // uses n_bodies_per_leaf again; unchanged unless n_points < 2^(levels+1)
      // n_bodies_per_leaf).
      const int levels      = mpi_partition_levels(mpi_communicator);
      const int median_leaf = std::max<int>(
        1,
        std::min<int>(prm->fmm_parameters.n_bodies_per_leaf,
                      (int)(n_points >> (levels + 1))));
      TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> median_tree(&point_cloud,
                                                          median_leaf);
      median_tree.buildKDtreeMedianSplit();
      AssertThrow(median_tree.getDepth() > levels,
                  ExcMessage("too few quadrature points for the number of "
                             "MPI ranks"));
      const auto groups =
        H2OpusWrappers::get_kdtree_level_groups(median_tree, levels);
      region_tree = H2OpusWrappers::build_region_cluster_tree(
        point_cloud,
        point_region,
        groups,
        prm->fmm_parameters.n_bodies_per_leaf);
      H2OpusWrappers::build_region_kdtree(kdtree, region_tree, point_region);
      // single-point (or collinear) leaves of small region fragments have
      // degenerate boxes, whose Chebyshev nodes would coincide
      double diam = 0;
      for (int d = 0; d < dim; ++d)
        {
          double lo, hi;
          kdtree.getBoundingBoxComponent(0, d, lo, hi);
          diam = std::max(diam, hi - lo);
        }
      H2OpusWrappers::inflate_degenerate_bounding_boxes(kdtree, 1e-6 * diam);
      print_region_tree_info(
        pcout, "density", kdtree, region_tree.node_region, point_region);
    }
  else
    kdtree.buildKDtreeMedianSplit();
  t_tree = MPI_Wtime();

  pcout << "QUAD KDtree Info:\n";
  pcout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
  pcout << "    Dimension: " << kdtree.getDim() << std::endl;
  pcout << "    Depth:     " << kdtree.getDepth() << std::endl;
  pcout << "    Level:    ";
  for (int level = 0; level < kdtree.getDepth(); ++level)
    pcout << " " << kdtree.getLevelSize(level);
  pcout << std::endl;

  // The density is sum_j K(x_i, x_j) w_j over the quadrature points x_j that
  // are not in cells attached to the cell of x_i (those pairs belong to the
  // Duffy near field). The admissible blocks of the H-matrix interpolate the
  // plain kernel and cannot exclude attached pairs, so excluding them only in
  // the dense blocks made the density depend on the cluster tree. Instead the
  // H-matrix computes the full sum and the attached pairs are subtracted
  // exactly below. DENSITY_LEGACY=1 restores the old behaviour.
  const bool legacy_density = std::getenv("DENSITY_LEGACY") != nullptr;
  VariableQuadFD<dim>        generator(prm);
  generator.set_exclude_attached_cells(legacy_density);
  H2OpusBoxEdgeAdmissibility                 global_admissibility(
    prm->fmm_parameters.eta);
  H2OpusWrappers::RegionBoxEdgeAdmissibility region_admissibility(
    prm->fmm_parameters.eta,
    region_tree.node_region,
    std::pow((double)prm->fmm_parameters.n_slices, 2 * dim));
  H2OpusAdmissibility &admissibility =
    region_aware ? static_cast<H2OpusAdmissibility &>(region_admissibility) :
                   static_cast<H2OpusAdmissibility &>(global_admissibility);

  DistributedHMatrix        quadhmatrix(n_points);
  distributedH2OpusHandle_t handle;
  h2opusCreateDistributedHandle(&handle);
  buildDistributedBasisTreeStructure(quadhmatrix.basis_tree,
                                     kdtree,
                                     prm->fmm_parameters.n_slices,
                                     handle);
  std::vector<int> level_slices(kdtree.getDepth(),
                                prm->fmm_parameters.n_slices);
  H2OpusWrappers::BoxEntrySharedQuadGenerator<VariableQuadFD<dim>, dim>
    entry_generator(generator,
                    region_aware ? &region_tree.node_region : nullptr);
  generateDistributedBasisTreeEntries<
    H2OpusWrappers::BoxEntrySharedQuadGenerator<VariableQuadFD<dim>, dim>>(
    quadhmatrix.basis_tree,
    kdtree,
    entry_generator,
    prm->fmm_parameters.n_slices,
    handle);
  BasisTree complete_tree;
  complete_tree.generateStructureFromKDTree(kdtree, 0, true, kdtree.getDepth());
  buildDistributedHNodeTreeStructure(kdtree,
                                     admissibility,
                                     quadhmatrix.hnodes,
                                     quadhmatrix.basis_tree,
                                     complete_tree,
                                     prm->fmm_parameters.n_bodies_per_leaf,
                                     handle);
  generateDistributedHNodeTreeEntries<
    H2OpusWrappers::BoxEntrySharedQuadGenerator<VariableQuadFD<dim>, dim>>(
    entry_generator,
    quadhmatrix.hnodes,
    quadhmatrix.basis_tree,
    kdtree,
    complete_tree,
    prm->fmm_parameters.n_slices,
    handle);
  generateCompressedBasisTreeStructure(quadhmatrix, complete_tree, handle);


  if (prm->triangulation_parameters.domain_type == "graded_rectangle" &&
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  MPI_Barrier(mpi_communicator);
  const double t_built = MPI_Wtime();
  pcout << "Hmatrix constructed in " << t_built - t_start << "s (tree "
        << t_tree - t_start << " s, entries " << t_built - t_tree << " s, "
        << (region_aware ? "region-aware" : "global kernel") << ")"
        << std::endl;

  double mem[3];
  mem[0] = quadhmatrix.getLocalDenseMemoryUsage();
  mem[1] = quadhmatrix.getLocalLowRankMemoryUsage();
  mem[2] = quadhmatrix.getLocalMemoryUsage();
  mpiErrchk(MPI_Allreduce(
    MPI_IN_PLACE, mem, 3, MPI_DOUBLE_PRECISION, MPI_SUM, mpi_communicator));
  pcout << "quadHmatrix memory usage before compression:" << mem[0]
        << " (dense) " << mem[1] << " (low rank) " << mem[2] << " GB (total)"
        << std::endl;
  if (compute_hmatrix_norms)
    {
      H2Opus_Real hmatrix_norm =
        distributed_hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(quadhmatrix,
                                                                 20,
                                                                 handle);
      pcout << "HMATRIX NORM: " << hmatrix_norm << std::endl;
    }

  // // Compress matrix
  // distributed_horthog(quadhmatrix, handle);
  // distributed_hcompress(quadhmatrix, 1e-4 * hmatrix_norm, handle);

  // double c_mem[4];
  // c_mem[0] = quadhmatrix.getLocalDenseMemoryUsage();
  // c_mem[1] = quadhmatrix.getLocalLowRankMemoryUsage();
  // c_mem[2] = quadhmatrix.getLocalMemoryUsage();
  // c_mem[3] = quadhmatrix.getLocalLowRankMemoryUsage();
  // mpiErrchk(MPI_Allreduce(
  //   MPI_IN_PLACE, c_mem, 4, MPI_DOUBLE_PRECISION, MPI_SUM,
  //   mpi_communicator));
  // pcout << "quadHmatrix memory usage  after compression: " << c_mem[0]
  //       << " (dense) " << c_mem[1] << " (low rank) " << c_mem[2]
  //       << " GB (total)" << std::endl;
  // H2Opus_Real c_hmatrix_norm =
  //   distributed_hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(quadhmatrix,
  //                                                            20,
  //                                                            handle);
  // pcout << "COMPRESSED HMATRIX NORM: " << c_hmatrix_norm << std::endl;

  const auto  &local_index_map = quadhmatrix.basis_tree.basis_branch.index_map;
  unsigned int nl              = local_index_map.size();

  // DENSITY_EXCLUDE_BUFFER=1: quadrature points of buffer cells (material 1) carry no
  // weight in the density, since the complement matrix already integrates the kernel
  // analytically over everything outside the disk (diagnostic switch).
  const bool        exclude_buffer = std::getenv("DENSITY_EXCLUDE_BUFFER") != nullptr;
  std::vector<char> buffer_cell(serial_triangulation.n_active_cells(), 0);
  {
    unsigned int c = 0, n_buffer = 0;
    for (const auto &cell : serial_triangulation.active_cell_iterators())
      {
        buffer_cell[c] = (cell->material_id() == 1);
        n_buffer += buffer_cell[c];
        ++c;
      }
    pcout << "   density: buffer cells " << (exclude_buffer ? "excluded" : "included")
          << " (" << n_buffer << " of " << c << " serial cells)" << std::endl;
  }
  thrust::host_vector<H2Opus_Real> x(nl), y(nl, 0);
  for (size_t i = 0; i < nl; i++)
    x[i] = (exclude_buffer &&
            buffer_cell[local_index_map[i] / quadrature_formula.size()]) ?
             0.0 :
             point_cloud.get_quadrature_weight(local_index_map[i]);

  distributed_hgemv(
    1.0, quadhmatrix, vec_ptr(x), nl, 0.0, vec_ptr(y), nl, 1, handle);

  {
    const unsigned int q_size  = quadrature_formula.size();
    const unsigned int n_cells = serial_triangulation.n_active_cells();
    // cells in the order of the shared quadrature-point array
    std::vector<std::vector<unsigned int>> vertex_to_cells(
      serial_triangulation.n_vertices());
    std::vector<std::vector<unsigned int>> cell_vertices(n_cells);
    std::vector<unsigned int>              cell_user_index(n_cells);
    {
      unsigned int c = 0;
      for (const auto &cell : serial_triangulation.active_cell_iterators())
        {
          for (const auto v : cell->vertex_indices())
            {
              vertex_to_cells[cell->vertex_index(v)].push_back(c);
              cell_vertices[c].push_back(cell->vertex_index(v));
            }
          cell_user_index[c] = cell->user_index();
          ++c;
        }
    }
    std::vector<std::vector<unsigned int>> attached(n_cells);
    const auto attached_cells =
      [&](const unsigned int c) -> const std::vector<unsigned int> & {
      auto &a = attached[c];
      if (a.empty())
        {
          for (const auto v : cell_vertices[c])
            a.insert(a.end(),
                     vertex_to_cells[v].begin(),
                     vertex_to_cells[v].end());
          std::sort(a.begin(), a.end());
          a.erase(std::unique(a.begin(), a.end()), a.end());
        }
      return a;
    };
    const auto point_of = [&](const unsigned int g) {
      Point<dim> p;
      for (unsigned int d = 0; d < dim; ++d)
        p[d] = quad_points_and_weights[g * (dim + 1) + d];
      return p;
    };
    const auto weight_of = [&](const unsigned int g) {
      return (exclude_buffer && buffer_cell[g / q_size]) ?
               0.0 :
               quad_points_and_weights[g * (dim + 1) + dim];
    };
    VariableKernelFD<dim> kernel(prm);
    const auto            kernel_at = [&](const unsigned int g,
                                const Point<dim>  &px,
                                const unsigned int j) {
      const Point<dim> py = point_of(j);
      return px.distance(py) == 0 ?
               0. :
               kernel.kernel_value(px,
                                   py,
                                   cell_user_index[g / q_size],
                                   cell_user_index[j / q_size]);
    };

    if (!legacy_density)
      for (unsigned int i = 0; i < nl; ++i)
        {
          const unsigned int g    = local_index_map[i];
          const Point<dim>   px   = point_of(g);
          double             near = 0;
          for (const unsigned int c2 : attached_cells(g / q_size))
            for (unsigned int q2 = 0; q2 < q_size; ++q2)
              {
                const unsigned int j = c2 * q_size + q2;
                if (j != g)
                  near += kernel_at(g, px, j) * weight_of(j);
              }
          y[i] -= near;
        }
    pcout << "   density: attached-cell pairs "
          << (legacy_density ? "excluded in dense blocks only (legacy)" :
                               "removed exactly")
          << " (H2 product and attached pairs "
          << Utilities::MPI::max(MPI_Wtime() - t_built, mpi_communicator)
          << " s)" << std::endl;

    // DENSITY_DIRECT_CHECK=<max points>: compare with the direct O(N^2) sum
    // on a sample of points when the cloud has at most that many points.
    const char *check = std::getenv("DENSITY_DIRECT_CHECK");
    if (check != nullptr && n_quad_points <= std::strtoul(check, nullptr, 10))
      {
        std::vector<char> is_attached(n_cells, 0);
        const unsigned int stride  = std::max(1u, nl / 400);
        double             max_rel = 0, sum_rel = 0, count = 0;
        for (unsigned int i = 0; i < nl; i += stride)
          {
            const unsigned int g = local_index_map[i];
            for (const unsigned int c2 : attached_cells(g / q_size))
              is_attached[c2] = 1;
            const Point<dim> px     = point_of(g);
            double           direct = 0;
            for (unsigned int j = 0; j < n_quad_points; ++j)
              if (!is_attached[j / q_size])
                direct += kernel_at(g, px, j) * weight_of(j);
            for (const unsigned int c2 : attached_cells(g / q_size))
              is_attached[c2] = 0;
            const double rel = std::abs(y[i] - direct) / std::abs(direct);
            max_rel          = std::max(max_rel, rel);
            sum_rel += rel;
            count += 1;
          }
        max_rel = Utilities::MPI::max(max_rel, mpi_communicator);
        sum_rel = Utilities::MPI::sum(sum_rel, mpi_communicator);
        count   = Utilities::MPI::sum(count, mpi_communicator);
        pcout << "   DENSITY DIRECT CHECK ("
              << (legacy_density ? "legacy" : "fixed") << "): " << count
              << " sampled points of " << n_quad_points
              << ", relative error max " << max_rel << " mean "
              << sum_rel / count << std::endl;
      }
  }

  std::vector<double> quad_values(quadrature_formula.size() *
                                  triangulation.n_locally_owned_active_cells());
  const unsigned int  n_mpi_processes =
    Utilities::MPI::n_mpi_processes(mpi_communicator);
  std::vector<std::vector<std::tuple<unsigned int, unsigned int, double>>>
    quad_map_temp(n_mpi_processes);

  for (unsigned int i = 0; i < nl; ++i)
    {
      unsigned int serial_cell_number =
        local_index_map[i] / quadrature_formula.size();
      unsigned int quad_index = local_index_map[i] % quadrature_formula.size();
      unsigned int subdomain_id = serial_cell_subdomain_ids[serial_cell_number];
      if (rank == subdomain_id)
        {
          quad_values[serial_parallel_cell_index_map[serial_cell_number] *
                        quadrature_formula.size() +
                      quad_index] = y[i];
        }
      else
        {
          quad_map_temp[subdomain_id].emplace_back(
            std::make_tuple(serial_cell_number, quad_index, y[i]));
        }
    }
  std::map<unsigned int,
           std::vector<std::tuple<unsigned int, unsigned int, double>>>
    quad_map;
  for (unsigned int r = 0; r < n_mpi_processes; ++r)
    quad_map.insert({r, quad_map_temp[r]});
  auto quad_from_other_processes =
    Utilities::MPI::some_to_some(mpi_communicator, quad_map);
  for (auto &it : quad_from_other_processes)
    for (unsigned int i = 0; i < it.second.size(); ++i)
      {
        quad_values[serial_parallel_cell_index_map[std::get<0>(it.second[i])] *
                      quadrature_formula.size() +
                    std::get<1>(it.second[i])] = std::get<2>(it.second[i]);
      }

  MPI_Win_free(&win);
  // free(quad_points_and_weights);
  MPI_Comm_free(&subcommunicator);


  h2opusDestroyDistributedHandle(handle);
  return quad_values;
}


template <int dim>
void
MPIVariableOrder<dim>::assemble_complement()
{
  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  QWitherdenVincentSimplex<dim>                     quad(2);
  FDAssembler::PerTaskData<dim>                     task(3);
  FDAssembler::ComplementAssemblingScratchData<dim> scratch(
    prm, mapping, fe, quad, update_flags);
  complement_matrix = 0;

  for (auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        FDAssembler::complement_cells_assembler(cell, scratch, task);
        for (unsigned int i = 0; i < task.dof_indices.size(); ++i)
          if (!far_field_constraints.is_constrained(task.dof_indices[i]))
            for (unsigned int j = 0; j < task.dof_indices.size(); ++j)
              if (!far_field_constraints.is_constrained(task.dof_indices[j]))
                {
                  complement_matrix.add(task.dof_indices[i],
                                        task.dof_indices[j],
                                        task.local_matrix(i, j));
                  complement_matrix.add(task.dof_indices[j],
                                        task.dof_indices[i],
                                        task.local_matrix(i, j));
                }
      }
  complement_matrix.compress(VectorOperation::add);
}


template <int dim>
void
MPIVariableOrder<dim>::compute_rhs()
{
  rhs = 0;
  FEValues<dim> fe_values(mapping,
                          fe,
                          quadrature_formula,
                          update_values | update_quadrature_points |
                            update_JxW_values);

  const unsigned int                   dofs_per_cell = fe.dofs_per_cell;
  std::vector<types::global_dof_index> local_indices(dofs_per_cell);

  Vector<double> cell_rhs(dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned() && cell->material_id() != 1)
      {
        fe_values.reinit(cell);
        cell->get_dof_indices(local_indices);

        cell_rhs = 0;
        for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
          {
            const double JxW        = fe_values.JxW(q);
            const auto   quad_point = fe_values.quadrature_point(q);
            const double f          = prm->rhs.value(quad_point);

            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              {
                const double U = fe_values.shape_value(i, q);
                cell_rhs[i] += U * f * JxW;
              }
          }
        far_field_constraints.distribute_local_to_global(cell_rhs,
                                                         local_indices,
                                                         rhs);
      }
  rhs.compress(VectorOperation::add);
  far_field_constraints.distribute(rhs);
}


template <int dim>
void
MPIVariableOrder<dim>::vmult(TrilinosWrappers::MPI::Vector       &dst,
                             const TrilinosWrappers::MPI::Vector &src) const
{
  dst = 0;
  TrilinosWrappers::MPI::Vector src_temp(src);
  far_field_constraints.distribute(src_temp);

  near_field_matrix.vmult_add(dst, src_temp);
  far_field_matrix.vmult_add(dst, src_temp);

  if (prm->triangulation_parameters.nonlocal_boundary_condition == false)
    complement_matrix.vmult_add(dst, src);

  distributedH2OpusHandle_t handle;
  h2opusCreateDistributedHandle(&handle);
  const auto  &local_index_map = hmatrix.basis_tree.basis_branch.index_map;
  unsigned int nl              = local_index_map.size();
  // DistributedHMatrix hm        = hmatrix;

  TrilinosWrappers::MPI::Vector    relevant_src(locally_owned_dofs,
                                             locally_relevant_dofs);
  thrust::host_vector<H2Opus_Real> y(nl, 0), x(nl);
  relevant_src = src_temp;
  for (unsigned int i = 0; i < nl; ++i)
    {
      // H2 point -> vertex (the pieces of a vertex share its value)
      const unsigned int ind =
        v_to_d_map.at(hmatrix_point_vertex[local_index_map[i]]);
      x[i] = relevant_src[ind];
    }

  distributed_hgemv(
    1.0, hmatrix, vec_ptr(x), nl, 0.0, vec_ptr(y), nl, 1, handle);

  // the rows of the pieces of a vertex (possibly on several ranks) add up
  TrilinosWrappers::MPI::Vector temp(locally_owned_dofs, mpi_communicator);
  temp = 0;
  std::vector<types::global_dof_index> indices(nl);
  std::vector<double>                  values(nl);
  for (unsigned int i = 0; i < nl; ++i)
    {
      const unsigned int ind =
        v_to_d_map.at(hmatrix_point_vertex[local_index_map[i]]);
      indices[i] = ind;
      values[i]  = y[i];
    }
  temp.add(indices, values);
  temp.compress(VectorOperation::add);

  temp *= -2.0;
  dst += temp;

  far_field_constraints.distribute(dst);
  h2opusDestroyDistributedHandle(handle);
}

template <int dim>
void
MPIVariableOrder<dim>::Tvmult(TrilinosWrappers::MPI::Vector       &dst,
                              const TrilinosWrappers::MPI::Vector &src) const
{
  vmult(dst, src);
}


template <int dim>
void
MPIVariableOrder<dim>::output_results(const std::string &filename,
                                      const std::string &output_directory) const
{
  TrilinosWrappers::MPI::Vector locally_relevant_solution(locally_owned_dofs,
                                                          locally_relevant_dofs,
                                                          mpi_communicator);
  locally_relevant_solution = solution;

  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(locally_relevant_solution,
                           filename,
                           DataOut<dim>::type_dof_data);

  Vector<float> subdomain(triangulation.n_active_cells());
  for (unsigned int i = 0; i < subdomain.size(); ++i)
    subdomain(i) = triangulation.locally_owned_subdomain();
  data_out.add_data_vector(subdomain,
                           "subdomain",
                           DataOut<dim>::type_cell_data);

  data_out.build_patches(mapping);
  data_out.write_vtu_with_pvtu_record(
    output_directory, filename, 0, mpi_communicator, 2, 8);
  pcout << "Write distributed solution file: " << output_directory << filename
        << "_00.pvtu" << std::endl;

  // get serial solution
  // TrilinosWrappers::MPI::Vector
  // distributed_dof_to_dof_map(locally_owned_dofs,
  //                                                          mpi_communicator);

  // const unsigned int rank =
  // Utilities::MPI::this_mpi_process(mpi_communicator);

  if (prm->triangulation_parameters.domain_type == "graded_rectangle" && 
      Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    GridTools::write_graded_rectangle_msh(
      "graded_rectangle.msh",
      prm->triangulation_parameters.domain_size,
      prm->triangulation_parameters.mesh_grading_varsigma,
      prm->triangulation_parameters.n_global_refinements);

  // MPI_Barrier(mpi_communicator);

  // for (auto cell : dof_handler.active_cell_iterators())
  //   if (cell->is_locally_owned())
  //     {
  //       std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
  //       cell->get_dof_indices(dof_indices);
  //       for (auto cell_serial : serial_dof_handler.active_cell_iterators())
  //         if (cell_serial->subdomain_id() == rank &&
  //             cell_serial->center().distance(cell->center()) < 1e-4)
  //           {
  //             std::vector<types::global_dof_index> serial_dof_indices(
  //               fe.dofs_per_cell);
  //             cell_serial->get_dof_indices(serial_dof_indices);

  //             for (const auto i : cell->vertex_indices())
  //               for (const auto j : cell_serial->vertex_indices())
  //                 if (cell->vertex(i).distance(cell_serial->vertex(j)) <
  //                 1e-4)
  //                   {
  //                     distributed_dof_to_dof_map[dof_indices[i]] =
  //                       (double)serial_dof_indices[j];
  //                   }
  //             break;
  //           }
  //     }

  // distributed_dof_to_dof_map.compress(VectorOperation::insert);

  // Vector<double> distributed_map(distributed_dof_to_dof_map);
  // Vector<double> distributed_solution(solution);

  // if (rank == 0)
  //   {
  //     Vector<double> serial_solution(distributed_solution.size());

  //     for (unsigned int i = 0; i < distributed_solution.size(); ++i)
  //       serial_solution[(unsigned int)distributed_map[i]] =
  //         distributed_solution[i];

  //     AssertThrow(serial_dof_handler.n_dofs() > 0,
  //                 ExcMessage("Serial DoFHandler is reset."));

  //     DataOut<dim> data_out;
  //     data_out.attach_dof_handler(serial_dof_handler);
  //     data_out.add_data_vector(serial_solution, "solution");
  //     data_out.build_patches(mapping);
  //     std::ofstream output("serial_solution.vtu");
  //     data_out.write_vtu(output);

  //     pcout << "Write serial solution file: serial_solution.vtu" <<
  //     std::endl;

  //     std::ofstream node_file;
  //     node_file.open("node.txt");
  //     {
  //       const auto &vertices = serial_triangulation.get_vertices();
  //       node_file << vertices.size() << std::endl;
  //       for (const auto &p : vertices)
  //         {
  //           for (unsigned int d = 0; d < dim; ++d)
  //             node_file << std::setprecision(16) << p[d] << "  ";
  //           node_file << std::endl;
  //         }
  //     }
  //     node_file.close();

  //     pcout << "Write node file: node.txt" << std::endl;

  //     std::ofstream solution_file;
  //     solution_file.open("solution.txt");
  //     {
  //       H2OpusWrappers::KernelFEM<dim> h2opus_operator(serial_dof_handler);
  //       std::vector<dealii::types::global_dof_index> v_to_d_map =
  //         h2opus_operator.get_vertex_to_dof_map();
  //       solution_file << serial_solution.size() << std::endl;
  //       for (unsigned int i = 0; i < serial_solution.size(); ++i)
  //         solution_file << std::setprecision(16)
  //                       << serial_solution[v_to_d_map[i]] << std::endl;
  //     }
  //     solution_file.close();

  //     pcout << "Write serial solution file: solution.txt" << std::endl;

  //     std::ofstream element_file;
  //     element_file.open("element.txt");
  //     {
  //       element_file << serial_triangulation.n_active_cells() << std::endl;
  //       for (const auto &cell : serial_triangulation.active_cell_iterators())
  //         {
  //           for (const auto v : cell->vertex_indices())
  //             element_file << cell->vertex_index(v) << "  ";
  //           element_file << std::endl;
  //         }
  //     }
  //     element_file.close();

  //     pcout << "Write element file: element.txt" << std::endl;
  //   }
}



template <int dim>
void
MPIVariableOrder<dim>::solve()
{
  timer.enter_subsection("Solve discrete system");

  SolverControl     solver_control(prm->solver_parameters.maxiter,
                               prm->solver_parameters.abstol);
  const std::string solver_name =
    (prm->solver_parameters.solver_type == "gmres" ?
       "GMRES" :
       (prm->solver_parameters.solver_type == "minres" ? "MINRES" : "CG"));

  pcout << "   solve with " << solver_name
        << " preconditioner=" << prm->solver_parameters.precondition_type
        << " abs_tol=" << prm->solver_parameters.abstol
        << " max_iter=" << prm->solver_parameters.maxiter << std::endl;

  if (prm->solver_parameters.solver_type == "cg")
    {
      SolverCG<TrilinosWrappers::MPI::Vector> solver(solver_control);

      if (prm->solver_parameters.print_iterations)
        solver.connect([&](const unsigned int iteration,
                           const double       check_value,
                           const TrilinosWrappers::MPI::Vector &) {
          pcout << "CG iterate " << iteration << ": " << check_value
                << std::endl;
          return SolverControl::success;
        });

      if (prm->solver_parameters.precondition_type == "identity" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;
          solver.solve(*this, solution, rhs, PreconditionIdentity());
        }
      if (prm->solver_parameters.precondition_type == "sparse" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          TrilinosWrappers::SparseMatrix nf_plus_ff;
          nf_plus_ff.copy_from(near_field_matrix);
          nf_plus_ff.add(1.0, far_field_matrix);

          PreconditionIdentity precon;
          InverseMatrix        nf_plus_ff_inverse(nf_plus_ff, precon);

          solver.solve(*this, solution, rhs, nf_plus_ff_inverse);
        }
      if (prm->solver_parameters.precondition_type == "constant" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          InverseSpectralFractionalLaplacian<dim> preconditioner(
            prm, prm->constant_order_parameters.order);
          preconditioner.initialize(*this);
          solver.solve(*this, solution, rhs, preconditioner);
        }
      if (prm->solver_parameters.precondition_type == "jacobi" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          VOJacobi<MPIVariableOrder<dim>>                          jacobi;
          typename VOJacobi<MPIVariableOrder<dim>>::AdditionalData data(
            prm->multigrid_parameters.smoother_parameter);
          jacobi.initialize(*this, data);
          solver.solve(*this, solution, rhs, jacobi);
        }
    }
  else if (prm->solver_parameters.solver_type == "gmres")
    {
      SolverGMRES<TrilinosWrappers::MPI::Vector> solver(solver_control);

      if (prm->solver_parameters.print_iterations)
        solver.connect([&](const unsigned int iteration,
                           const double       check_value,
                           const TrilinosWrappers::MPI::Vector &) {
          pcout << "GMRES iterate " << iteration << ": " << check_value
                << std::endl;
          return SolverControl::success;
        });

      if (prm->solver_parameters.precondition_type == "identity" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;
          solver.solve(*this, solution, rhs, PreconditionIdentity());
        }
      if (prm->solver_parameters.precondition_type == "sparse" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          TrilinosWrappers::SparseMatrix nf_plus_ff;
          nf_plus_ff.copy_from(near_field_matrix);
          nf_plus_ff.add(1.0, far_field_matrix);

          PreconditionIdentity precon;
          InverseMatrix        nf_plus_ff_inverse(nf_plus_ff, precon);

          solver.solve(*this, solution, rhs, nf_plus_ff_inverse);
        }
      if (prm->solver_parameters.precondition_type == "constant" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          InverseSpectralFractionalLaplacian<dim> preconditioner(
            prm, prm->constant_order_parameters.order);
          preconditioner.initialize(*this);
          solver.solve(*this, solution, rhs, preconditioner);
        }
      if (prm->solver_parameters.precondition_type == "jacobi" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          VOJacobi<MPIVariableOrder<dim>>                          jacobi;
          typename VOJacobi<MPIVariableOrder<dim>>::AdditionalData data(
            prm->multigrid_parameters.smoother_parameter);
          jacobi.initialize(*this, data);
          solver.solve(*this, solution, rhs, jacobi);
        }
    }
  else if (prm->solver_parameters.solver_type == "minres")
    {
      SolverMinRes<TrilinosWrappers::MPI::Vector> solver(solver_control);

      if (prm->solver_parameters.print_iterations)
        solver.connect([&](const unsigned int iteration,
                           const double       check_value,
                           const TrilinosWrappers::MPI::Vector &) {
          pcout << "MINRES iterate " << iteration << ": " << check_value
                << std::endl;
          return SolverControl::success;
        });

      if (prm->solver_parameters.precondition_type == "identity" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;
          solver.solve(*this, solution, rhs, PreconditionIdentity());
        }
      if (prm->solver_parameters.precondition_type == "sparse" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          TrilinosWrappers::SparseMatrix nf_plus_ff;
          nf_plus_ff.copy_from(near_field_matrix);
          nf_plus_ff.add(1.0, far_field_matrix);

          PreconditionIdentity precon;
          InverseMatrix        nf_plus_ff_inverse(nf_plus_ff, precon);

          solver.solve(*this, solution, rhs, nf_plus_ff_inverse);
        }
      if (prm->solver_parameters.precondition_type == "constant" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          InverseSpectralFractionalLaplacian<dim> preconditioner(
            prm, prm->constant_order_parameters.order);
          preconditioner.initialize(*this);
          solver.solve(*this, solution, rhs, preconditioner);
        }
      if (prm->solver_parameters.precondition_type == "jacobi" ||
          prm->solver_parameters.precondition_type == "all")
        {
          solution = 0;

          VOJacobi<MPIVariableOrder<dim>>                          jacobi;
          typename VOJacobi<MPIVariableOrder<dim>>::AdditionalData data(
            prm->multigrid_parameters.smoother_parameter);
          jacobi.initialize(*this, data);
          solver.solve(*this, solution, rhs, jacobi);
        }
    }
  else
    AssertThrow(false,
                ExcMessage("Unsupported solver type. Use cg, gmres or minres."));

  pcout << "   " << solver_name << " finished at step "
        << solver_control.last_step() << " with residual "
        << solver_control.last_value() << std::endl;

  far_field_constraints.distribute(solution);
  timer.leave_subsection();
}

template <int dim>
void
MPIVariableOrder<dim>::compute_error(
  const std::function<double(const Point<dim> &)> &exact_solution)
{
  TrilinosWrappers::MPI::Vector locally_relevant_solution(locally_owned_dofs,
                                                          locally_relevant_dofs,
                                                          mpi_communicator);
  locally_relevant_solution = solution;
  auto sol_function =
    std::make_shared<ScalarFunctionFromFunctionObject<dim>>(exact_solution);
  Vector<float> difference_per_cell_l2(triangulation.n_active_cells());
  VectorTools::integrate_difference(mapping,
                                    dof_handler,
                                    locally_relevant_solution,
                                    *sol_function,
                                    difference_per_cell_l2,
                                    QWitherdenVincentSimplex<dim>(2),
                                    VectorTools::L2_norm);
  double error = VectorTools::compute_global_error(triangulation,
                                                   difference_per_cell_l2,
                                                   VectorTools::L2_norm);

  pcout << " L2 error: " << error << std::endl;



  // QWitherdenVincentSimplex<dim> err_quad(2);

  // FEValues<dim> fe_v(mapping,
  //                    fe,
  //                    err_quad,
  //                    update_values | update_quadrature_points |
  //                      update_JxW_values);

  // double              energy_error_by_processor = 0;
  // std::vector<double> quad_solution_values(err_quad.size());
  // for (auto &cell : dof_handler.active_cell_iterators())
  //   if (cell->is_locally_owned() && cell->material_id() != 1)
  //     {
  //       fe_v.reinit(cell);
  //       fe_v.get_function_values(locally_relevant_solution,
  //                                quad_solution_values);
  //       for (unsigned int q = 0; q < err_quad.size(); ++q)
  //         {
  //           const auto   qpoint   = fe_v.quadrature_point(q);
  //           const double f_quad   = prm->rhs.value(qpoint);
  //           const double sol_quad = sol_function->value(qpoint);
  //           const double JxW      = fe_v.JxW(q);
  //           energy_error_by_processor +=
  //             f_quad * (sol_quad - quad_solution_values[q]) * JxW;
  //         }
  //     }
  // pcout << " Energy error: "
  //       << sqrt(
  //            Utilities::MPI::sum(energy_error_by_processor,
  //            mpi_communicator))
  //       << std::endl;
}


template <int dim>
void
MPIVariableOrder<dim>::run_disk()
{
  make_grid();
  setup_system();
  compute_rhs();
  assemble_system();
  assemble_complement();
  solve();
  output_results();
}



template <int dim>
void
MPIVariableOrder<dim>::run()
{
  make_grid();
  setup_system();
  compute_rhs();
  assemble_system();
  solve();
  output_results();
}


template <int dim>
void
MPIVariableOrder<dim>::run_covariance()
{
  // Build the grid and distribute DoFs (cheap); the expensive operator
  // assembly is deferred until we actually need to solve.
  make_grid();
  setup_system();

  const unsigned int this_rank =
    Utilities::MPI::this_mpi_process(mpi_communicator);

  // ---------------------------------------------------------------------
  // 1. Export interior DoF support points and a land/water tag.
  //    Tag: 1 = land (adjacent interior cell user_index in {1,3}),
  //         2 = water (user_index in {2,4}). Exterior-only DoFs are skipped.
  // ---------------------------------------------------------------------
  std::map<types::global_dof_index, Point<dim>> support_points;
  DoFTools::map_dofs_to_support_points(mapping, dof_handler, support_points);

  std::map<types::global_dof_index, unsigned int> dof_land_count;
  std::map<types::global_dof_index, unsigned int> dof_water_count;
  std::vector<types::global_dof_index> cell_dofs(fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned() && cell->material_id() != 1)
      {
        cell->get_dof_indices(cell_dofs);
        const unsigned int ui      = cell->user_index();
        const bool         is_land = (ui == 1 || ui == 3);
        for (const auto d : cell_dofs)
          {
            if (is_land)
              dof_land_count[d] += 1;
            else
              dof_water_count[d] += 1;
          }
      }

  // (global_index, x, y, tag, constrained) for locally-owned interior DoFs.
  //   constrained = 1 if the DoF is constrained (hanging/boundary), 0 if free.
  //   A unit e_j RHS at a constrained DoF breaks the fractional CG solve
  //   (nan at step 1), so the Python pipeline must select only free DoFs.
  std::vector<std::array<double, 5>> local_rows;
  for (const auto &kv : support_points)
    {
      const auto gi = kv.first;
      if (!locally_owned_dofs.is_element(gi))
        continue;
      const unsigned int land =
        dof_land_count.count(gi) ? dof_land_count[gi] : 0;
      const unsigned int water =
        dof_water_count.count(gi) ? dof_water_count[gi] : 0;
      if (land == 0 && water == 0)
        continue; // exterior-only DoF
      const double tag = (land >= water) ? 1.0 : 2.0;
      const double constrained =
        far_field_constraints.is_constrained(gi) ? 1.0 : 0.0;
      local_rows.push_back(
        {static_cast<double>(gi), kv.second[0], kv.second[1], tag,
         constrained});
    }

  const auto all_rows = Utilities::MPI::gather(mpi_communicator, local_rows, 0);
  if (this_rank == 0)
    {
      std::ofstream out(prm->covariance_parameters.dof_support_points_file);
      out << std::setprecision(12);
      out << "# global_dof_index x y tag(1=land,2=water) constrained(1=constrained)\n";
      for (const auto &chunk : all_rows)
        for (const auto &r : chunk)
          out << static_cast<long long>(r[0]) << ' ' << r[1] << ' ' << r[2]
              << ' ' << static_cast<int>(r[3]) << ' '
              << static_cast<int>(r[4]) << '\n';
      pcout << "Wrote DoF support points to "
            << prm->covariance_parameters.dof_support_points_file << std::endl;
    }

  // If no observation list is provided, we only export the support points.
  const std::string obs_file =
    prm->covariance_parameters.observation_dof_file;
  if (obs_file.empty())
    {
      pcout << "No observation dof file provided; exported support points only."
            << std::endl;
      return;
    }

  // ---------------------------------------------------------------------
  // 2. Read observation DoF indices (rank 0 reads, then broadcast).
  // ---------------------------------------------------------------------
  std::vector<types::global_dof_index> obs_dofs;
  if (this_rank == 0)
    {
      std::ifstream in(obs_file);
      AssertThrow(in, ExcMessage("Cannot open observation dof file: " +
                                 obs_file));
      types::global_dof_index j;
      while (in >> j)
        obs_dofs.push_back(j);
    }
  obs_dofs            = Utilities::MPI::broadcast(mpi_communicator, obs_dofs, 0);
  const unsigned int n_obs = obs_dofs.size();
  pcout << "Computing covariance at " << n_obs << " observation DoFs."
        << std::endl;

  // Now assemble the variable-order operator A(theta) (expensive H-matrix).
  assemble_system();

  // NOTE: Do NOT call assemble_complement() here. For the covariance path
  // (unit e_j right-hand sides) assemble_complement() fills complement_matrix
  // with entries that make the operator's vmult return NaN (|A*rhs|=nan, CG
  // fails at step 1). The working MA sample path (MPIMaTest.GenerateSamples)
  // does only make_grid->setup_system->assemble_system->solve and leaves
  // complement_matrix at zero, which is what we need here.
  // if (prm->triangulation_parameters.nonlocal_boundary_condition == false)
  //   assemble_complement();

  // ---------------------------------------------------------------------
  // 3. Assemble the interior FE mass matrix M (material_id != 1).
  //    This matches the noise model Cov(rhs) = M, so that
  //    Cov(u) = A^{-1} M A^{-1}.
  // ---------------------------------------------------------------------
  TrilinosWrappers::SparseMatrix mass_matrix;
  {
    DynamicSparsityPattern dsp(locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(dof_handler,
                                    dsp,
                                    far_field_constraints,
                                    false);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs,
                                               mpi_communicator,
                                               locally_relevant_dofs);
    mass_matrix.reinit(locally_owned_dofs,
                       locally_owned_dofs,
                       dsp,
                       mpi_communicator);

    FEValues<dim>      fev(mapping,
                     fe,
                     quadrature_formula,
                     update_values | update_JxW_values);
    const unsigned int dpc = fe.dofs_per_cell;
    FullMatrix<double> cell_m(dpc, dpc);
    std::vector<types::global_dof_index> idx(dpc);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() && cell->material_id() != 1)
        {
          fev.reinit(cell);
          cell->get_dof_indices(idx);
          cell_m = 0;
          for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
            for (unsigned int i = 0; i < dpc; ++i)
              for (unsigned int jj = 0; jj < dpc; ++jj)
                cell_m(i, jj) += fev.shape_value(i, q) *
                                 fev.shape_value(jj, q) * fev.JxW(q);
          far_field_constraints.distribute_local_to_global(cell_m,
                                                           idx,
                                                           mass_matrix);
        }
    mass_matrix.compress(VectorOperation::add);
  }

  // ---------------------------------------------------------------------
  // 4. For each observation DoF j_k, solve A w_k = e_{j_k}.
  // ---------------------------------------------------------------------
  std::vector<TrilinosWrappers::MPI::Vector> W(n_obs);
  for (unsigned int k = 0; k < n_obs; ++k)
    {
      rhs = 0;
      if (locally_owned_dofs.is_element(obs_dofs[k]))
        rhs[obs_dofs[k]] = 1.0;
      rhs.compress(VectorOperation::insert);

      if (k == 0)
        {
          // Diagnostic: verify the operator A is finite on the unit RHS.
          TrilinosWrappers::MPI::Vector Ar(locally_owned_dofs,
                                           mpi_communicator);
          this->vmult(Ar, rhs);
          pcout << "   [diag] |rhs|=" << rhs.l2_norm()
                << "  |A*rhs|=" << Ar.l2_norm() << std::endl;
        }

      solve(); // solution <- A^{-1} rhs, constraints distributed inside

      W[k].reinit(locally_owned_dofs, mpi_communicator);
      W[k] = solution;
      pcout << "   covariance column " << (k + 1) << "/" << n_obs << " done"
            << std::endl;
    }

  // ---------------------------------------------------------------------
  // 5. Sigma_{ab} = w_a^T M w_b  (global dot products are MPI-reduced).
  // ---------------------------------------------------------------------
  FullMatrix<double>            Sigma(n_obs, n_obs);
  TrilinosWrappers::MPI::Vector Mw(locally_owned_dofs, mpi_communicator);
  for (unsigned int b = 0; b < n_obs; ++b)
    {
      mass_matrix.vmult(Mw, W[b]);
      for (unsigned int a = 0; a <= b; ++a)
        {
          const double v = W[a] * Mw;
          Sigma(a, b)    = v;
          Sigma(b, a)    = v;
        }
    }

  if (this_rank == 0)
    {
      std::ofstream out(prm->covariance_parameters.covariance_output_file);
      out << std::setprecision(14);
      for (unsigned int a = 0; a < n_obs; ++a)
        for (unsigned int b = 0; b < n_obs; ++b)
          out << Sigma(a, b) << (b + 1 < n_obs ? ' ' : '\n');
      pcout << "Wrote covariance (" << n_obs << "x" << n_obs << ") to "
            << prm->covariance_parameters.covariance_output_file << std::endl;
    }
}


// ---------------------------------------------------------------------------
// Scalable-MLE log-likelihood (Section 5) — trusted reference target.
//
// This builds ONLY the small, memory-safe reference marginal covariance that
// the scalable TLR identity route will later be validated against.  It reuses
// the exact operator-extraction path of run_covariance() (per-observation CG
// solves A w_k = e_{j_k} and the consistent FE mass M), so it never forms a
// dense N_f x N_f matrix and stays cheap.  Model:
//     y = D H_o u + eps,  eps ~ N(0, sigma_o^2 I),  u ~ N(0, A^{-1} M A^{-1})
//     Sigma_ab  = w_a^T M w_b        (w_k = A^{-1} e_{j_k}, exactly as
//                                     run_covariance)
//     C         = D Sigma D + sigma_o^2 I,     D = diag(1/mu)
//     logdetC_ref = 2 sum log diag(chol(C)),   quad_ref = y^T C^{-1} y
//
// The determinant/Woodbury identities themselves are pure linear algebra and
// are already validated numerically (inverse_problem/validate_sec5_identities
// .py).  The remaining in-solver risk is (i) correct operator/mass/observation
// extraction — covered here — and (ii) TLR approximation accuracy of the
// identity route — covered by P2 against this reference.  A lumped diagonal
// mass m_i is also reported here for the P2 identity route.
// ---------------------------------------------------------------------------
template <int dim>
void
MPIVariableOrder<dim>::run_likelihood()
{
  const unsigned int this_rank =
    Utilities::MPI::this_mpi_process(mpi_communicator);

  make_grid();
  setup_system();

  const unsigned int N = dof_handler.n_dofs();
  pcout << "   [loglik] global DoFs N = " << N << std::endl;

  // -------------------------------------------------------------------
  // [diag] Classify far_field constraints on this mesh: a hanging-node
  //   constraint interpolates from OTHER DoFs (non-empty entry list), while a
  //   Dirichlet/exterior u=0 constraint has an empty entry list.  Only the
  //   former makes the condensed mass C^T M C non-diagonal and thus breaks the
  //   cheap log-det identity.
  // -------------------------------------------------------------------
  {
    unsigned int n_hanging_loc = 0, n_dirichlet_loc = 0;
    for (const auto i : locally_owned_dofs)
      if (far_field_constraints.is_constrained(i))
        {
          const auto *entries = far_field_constraints.get_constraint_entries(i);
          if (entries != nullptr && !entries->empty())
            ++n_hanging_loc;
          else
            ++n_dirichlet_loc;
        }
    const unsigned int n_hanging =
      Utilities::MPI::sum(n_hanging_loc, mpi_communicator);
    const unsigned int n_dirichlet =
      Utilities::MPI::sum(n_dirichlet_loc, mpi_communicator);
    pcout << "   [diag] far_field constraints: hanging(interpolated)="
          << n_hanging << "  dirichlet/exterior(u=0)=" << n_dirichlet
          << std::endl;
  }

  // -------------------------------------------------------------------
  // 1. Observation DoF indices (rank 0 reads, then broadcast), exactly as
  //    run_covariance().  If no file is given we synthesize a small set on a
  //    single rank from free interior DoFs (validation convenience only).
  // -------------------------------------------------------------------
  std::vector<types::global_dof_index> obs_dofs;
  {
    const std::string obs_file =
      prm->covariance_parameters.observation_dof_file;
    if (!obs_file.empty())
      {
        if (this_rank == 0)
          {
            std::ifstream in(obs_file);
            AssertThrow(in, ExcMessage("Cannot open observation dof file: " +
                                       obs_file));
            types::global_dof_index j;
            while (in >> j)
              obs_dofs.push_back(j);
          }
        obs_dofs = Utilities::MPI::broadcast(mpi_communicator, obs_dofs, 0);
      }
    else
      {
        // Pick a small strided subset of globally-free DoFs.  A DoF is
        // considered free only if NO rank marks it constrained (a boundary or
        // hanging-node DoF can be unconstrained on its owner but constrained
        // as a relevant DoF elsewhere), so that the e_j RHS is always valid.
        std::vector<types::global_dof_index> local_constrained;
        for (const auto i : locally_relevant_dofs)
          if (far_field_constraints.is_constrained(i))
            local_constrained.push_back(i);
        const auto gathered =
          Utilities::MPI::gather(mpi_communicator, local_constrained, 0);
        if (this_rank == 0)
          {
            std::set<types::global_dof_index> constrained;
            for (const auto &chunk : gathered)
              constrained.insert(chunk.begin(), chunk.end());
            std::vector<types::global_dof_index> all_free;
            for (types::global_dof_index i = 0; i < N; ++i)
              if (!constrained.count(i))
                all_free.push_back(i);
            const unsigned int Nf     = all_free.size();
            const unsigned int n_pick = std::min<unsigned int>(16, Nf);
            const unsigned int stride = std::max<unsigned int>(1, Nf / n_pick);
            for (unsigned int f = 0; f < Nf && obs_dofs.size() < n_pick;
                 f += stride)
              obs_dofs.push_back(all_free[f]);
          }
        obs_dofs = Utilities::MPI::broadcast(mpi_communicator, obs_dofs, 0);
        pcout << "   [loglik] no obs file; synthesized " << obs_dofs.size()
              << " observation DoFs." << std::endl;
      }
  }
  // -------------------------------------------------------------------
  // 1b. Observation interpolation matrix H_o.  Each observation k contributes
  //     a row of (global DoF, weight) pairs with weight = phi_dof(x_k):
  //       * DoF mode (default): H_o is a selection, Hrows[k] = {(j_k, 1)}.
  //       * Coordinate mode ("Observation coords file"): the finite-element
  //         basis is evaluated at each x_k (general interpolation, so P =
  //         H_o^T D^2 H_o is NOT diagonal).  Points outside the domain or in
  //         the exterior material (id 1) are dropped, and the matching data
  //         replicate rows are dropped with them (kept_raw records which raw
  //         input rows survived).
  // -------------------------------------------------------------------
  std::vector<std::vector<std::pair<types::global_dof_index, double>>> Hrows;
  std::vector<Point<dim>>   obs_xy;   // observation coordinates
  std::vector<int>          kept_raw; // final obs -> raw input row index
  std::vector<unsigned int> obs_ui;   // user_index of the cell holding each obs
  const std::string         obs_coords_file =
    prm->covariance_parameters.observation_coords_file;

  if (obs_coords_file.empty())
    {
      // DoF mode: unit selection rows from obs_dofs.
      const unsigned int n_dof_obs = obs_dofs.size();
      AssertThrow(n_dof_obs > 0, ExcMessage("No observation DoFs."));
      for (unsigned int k = 0; k < n_dof_obs; ++k)
        if (locally_relevant_dofs.is_element(obs_dofs[k]))
          AssertThrow(
            !far_field_constraints.is_constrained(obs_dofs[k]),
            ExcMessage("Observation DoF " + std::to_string(obs_dofs[k]) +
                       " is constrained; pick a free DoF."));
      Hrows.resize(n_dof_obs);
      obs_xy.resize(n_dof_obs);
      kept_raw.resize(n_dof_obs);
      obs_ui.assign(n_dof_obs, 0u); // DoF mode: single (global) region
      std::map<types::global_dof_index, Point<dim>> sp_map;
      DoFTools::map_dofs_to_support_points(mapping, dof_handler, sp_map);
      for (unsigned int k = 0; k < n_dof_obs; ++k)
        {
          Hrows[k].emplace_back(obs_dofs[k], 1.0);
          kept_raw[k]    = static_cast<int>(k);
          const auto it  = sp_map.find(obs_dofs[k]);
          if (it != sp_map.end())
            obs_xy[k] = it->second;
        }
    }
  else
    {
      // Coordinate mode: read "x y" per line on rank 0, broadcast.
      std::vector<double> flat_xy;
      if (this_rank == 0)
        {
          std::ifstream in(obs_coords_file);
          AssertThrow(in, ExcMessage("Cannot open observation coords file: " +
                                     obs_coords_file));
          std::string line;
          while (std::getline(in, line))
            {
              if (line.empty() || line[0] == '#')
                continue;
              std::istringstream ss(line);
              double             xv, yv;
              if (ss >> xv >> yv)
                {
                  flat_xy.push_back(xv);
                  flat_xy.push_back(yv);
                }
            }
        }
      flat_xy = Utilities::MPI::broadcast(mpi_communicator, flat_xy, 0);
      const unsigned int n_raw = flat_xy.size() / dim;
      AssertThrow(n_raw > 0, ExcMessage("Empty observation coords file."));

      // Locate each point; a point is OWNED by the lowest-rank process whose
      // locally-owned, non-exterior cell contains it.  Only the owner builds
      // the interpolation row, so no cross-rank duplicate handling is needed.
      GridTools::Cache<dim> cache(triangulation, mapping);
      const int             big = std::numeric_limits<int>::max();
      std::vector<int>      owner(n_raw, big);
      std::vector<std::vector<std::pair<types::global_dof_index, double>>>
                                           local_rows(n_raw);
      std::vector<unsigned int>            local_ui(n_raw, 0u);
      std::vector<types::global_dof_index> cell_dofs(fe.dofs_per_cell);
      for (unsigned int r = 0; r < n_raw; ++r)
        {
          Point<dim> x;
          for (unsigned int d = 0; d < dim; ++d)
            x[d] = flat_xy[r * dim + d];
          try
            {
              const auto res =
                GridTools::find_active_cell_around_point(cache, x);
              const auto &cell = res.first;
              if (cell == triangulation.end() || !cell->is_locally_owned() ||
                  cell->material_id() == 1)
                continue;
              const Point<dim> p_unit = res.second;
              typename DoFHandler<dim>::active_cell_iterator dcell(
                &triangulation, cell->level(), cell->index(), &dof_handler);
              dcell->get_dof_indices(cell_dofs);
              for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
                {
                  const double w = fe.shape_value(i, p_unit);
                  if (std::abs(w) > 1e-14 &&
                      !far_field_constraints.is_constrained(cell_dofs[i]))
                    local_rows[r].emplace_back(cell_dofs[i], w);
                }
              if (!local_rows[r].empty())
                {
                  owner[r]    = static_cast<int>(this_rank);
                  local_ui[r] = cell->user_index();
                }
            }
          catch (...)
            {
              // point not located in any cell on this rank
            }
        }
      Utilities::MPI::min(owner, mpi_communicator, owner);

      // Serialize the owner's rows, gather to rank 0, assemble and broadcast.
      // Layout per owned obs: raw_index, count, then (dof, weight) * count.
      std::vector<double> send;
      for (unsigned int r = 0; r < n_raw; ++r)
        if (owner[r] == static_cast<int>(this_rank))
          {
            send.push_back(static_cast<double>(r));
            send.push_back(static_cast<double>(local_ui[r]));
            send.push_back(static_cast<double>(local_rows[r].size()));
            for (const auto &e : local_rows[r])
              {
                send.push_back(static_cast<double>(e.first));
                send.push_back(e.second);
              }
          }
      const auto gathered = Utilities::MPI::gather(mpi_communicator, send, 0);

      std::vector<double> flat_rows; // rank 0 assembles, then broadcasts
      if (this_rank == 0)
        {
          std::vector<std::vector<std::pair<types::global_dof_index, double>>>
            rows(n_raw);
          std::vector<unsigned int> rows_ui(n_raw, 0u);
          std::vector<char> filled(n_raw, 0);
          for (const auto &chunk : gathered)
            {
              size_t p = 0;
              while (p < chunk.size())
                {
                  const unsigned int r =
                    static_cast<unsigned int>(chunk[p++] + 0.5);
                  const unsigned int ui =
                    static_cast<unsigned int>(chunk[p++] + 0.5);
                  const unsigned int cnt =
                    static_cast<unsigned int>(chunk[p++] + 0.5);
                  for (unsigned int c = 0; c < cnt; ++c)
                    {
                      const types::global_dof_index g =
                        static_cast<types::global_dof_index>(chunk[p++] + 0.5);
                      const double w = chunk[p++];
                      rows[r].emplace_back(g, w);
                    }
                  rows_ui[r] = ui;
                  filled[r]  = 1;
                }
            }
          unsigned int n_out = 0, n_drop = 0;
          for (unsigned int r = 0; r < n_raw; ++r)
            (filled[r] ? n_out : n_drop)++;
          std::cerr << "[loglik] coords mode: " << n_out << " of " << n_raw
                    << " observation points located in domain (" << n_drop
                    << " dropped)." << std::endl;
          // Serialize kept rows: n_out, then per obs: raw_index, user_index,
          // count, then (dof,weight)*count.
          flat_rows.push_back(static_cast<double>(n_out));
          for (unsigned int r = 0; r < n_raw; ++r)
            if (filled[r])
              {
                flat_rows.push_back(static_cast<double>(r));
                flat_rows.push_back(static_cast<double>(rows_ui[r]));
                flat_rows.push_back(static_cast<double>(rows[r].size()));
                for (const auto &e : rows[r])
                  {
                    flat_rows.push_back(static_cast<double>(e.first));
                    flat_rows.push_back(e.second);
                  }
              }
        }
      flat_rows = Utilities::MPI::broadcast(mpi_communicator, flat_rows, 0);

      size_t             p     = 0;
      const unsigned int n_out = static_cast<unsigned int>(flat_rows[p++] + 0.5);
      Hrows.resize(n_out);
      obs_xy.resize(n_out);
      kept_raw.resize(n_out);
      obs_ui.resize(n_out);
      for (unsigned int k = 0; k < n_out; ++k)
        {
          const unsigned int r =
            static_cast<unsigned int>(flat_rows[p++] + 0.5);
          const unsigned int ui =
            static_cast<unsigned int>(flat_rows[p++] + 0.5);
          const unsigned int cnt =
            static_cast<unsigned int>(flat_rows[p++] + 0.5);
          kept_raw[k] = static_cast<int>(r);
          obs_ui[k]   = ui;
          for (unsigned int d = 0; d < dim; ++d)
            obs_xy[k][d] = flat_xy[r * dim + d];
          for (unsigned int c = 0; c < cnt; ++c)
            {
              const types::global_dof_index g =
                static_cast<types::global_dof_index>(flat_rows[p++] + 0.5);
              const double w = flat_rows[p++];
              Hrows[k].emplace_back(g, w);
            }
        }
    }

  const unsigned int n_o = Hrows.size();
  AssertThrow(n_o > 0, ExcMessage("No observations."));

  // Now assemble the variable-order operator A(theta).
  assemble_system();

  // -------------------------------------------------------------------
  // 2. Consistent interior FE mass matrix M (material_id != 1), identical to
  //    run_covariance().  Cov(u) = A^{-1} M A^{-1}.
  //    Also accumulate the lumped diagonal m_i (row-sum) for the P2 identity
  //    route and report it as a diagnostic.
  // -------------------------------------------------------------------
  TrilinosWrappers::SparseMatrix mass_matrix;
  std::vector<double>            m_lumped_local(N, 0.0);
  {
    DynamicSparsityPattern dsp(locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(dof_handler,
                                    dsp,
                                    far_field_constraints,
                                    false);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs,
                                               mpi_communicator,
                                               locally_relevant_dofs);
    mass_matrix.reinit(locally_owned_dofs,
                       locally_owned_dofs,
                       dsp,
                       mpi_communicator);

    FEValues<dim>      fev(mapping,
                     fe,
                     quadrature_formula,
                     update_values | update_JxW_values);
    const unsigned int dpc = fe.dofs_per_cell;
    FullMatrix<double> cell_m(dpc, dpc);
    std::vector<types::global_dof_index> idx(dpc);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() && cell->material_id() != 1)
        {
          fev.reinit(cell);
          cell->get_dof_indices(idx);
          cell_m = 0;
          for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
            for (unsigned int i = 0; i < dpc; ++i)
              {
                m_lumped_local[idx[i]] += fev.shape_value(i, q) * fev.JxW(q);
                for (unsigned int jj = 0; jj < dpc; ++jj)
                  cell_m(i, jj) += fev.shape_value(i, q) *
                                   fev.shape_value(jj, q) * fev.JxW(q);
              }
          far_field_constraints.distribute_local_to_global(cell_m,
                                                           idx,
                                                           mass_matrix);
        }
    mass_matrix.compress(VectorOperation::add);
  }

  // -------------------------------------------------------------------
  // 3. Per-observation solves A w_k = h_k, where h_k is the k-th column of
  //    H_o^T (the interpolation weights of observation k; a single unit entry
  //    in DoF mode).  Then Sigma_{ab} = w_a^T M w_b = (H_o A^{-1} M A^{-1}
  //    H_o^T)_{ab} = R_{ab}.  (bounded: n_o CG solves).
  // -------------------------------------------------------------------
  std::vector<TrilinosWrappers::MPI::Vector> W(n_o);
  for (unsigned int k = 0; k < n_o; ++k)
    {
      rhs = 0;
      for (const auto &e : Hrows[k])
        if (locally_owned_dofs.is_element(e.first))
          rhs[e.first] = e.second;
      rhs.compress(VectorOperation::insert);
      solve(); // solution <- A^{-1} rhs, constraints distributed inside
      W[k].reinit(locally_owned_dofs, mpi_communicator);
      W[k] = solution;
      pcout << "   [loglik] observation column " << (k + 1) << "/" << n_o
            << " done" << std::endl;
    }

  // -------------------------------------------------------------------
  // 4. Sigma_{ab} = w_a^T M w_b, with the LUMPED mass M = diag(m_i) that the
  //    Section 5 model (and Algorithm 1) is defined with.  Using the lumped
  //    mass here makes the reference C consistent with the identity route
  //    Q = A M^{-1} A; the consistent FE mass would define a different model.
  // -------------------------------------------------------------------
  std::vector<double> m_glob(N, 0.0);
  Utilities::MPI::sum(m_lumped_local, mpi_communicator, m_glob);

  Eigen::MatrixXd Sigma(n_o, n_o);
  for (unsigned int b = 0; b < n_o; ++b)
    for (unsigned int a = 0; a <= b; ++a)
      {
        double v_local = 0.0;
        for (const auto i : locally_owned_dofs)
          v_local += m_glob[i] * W[a][i] * W[b][i];
        const double v = Utilities::MPI::sum(v_local, mpi_communicator);
        Sigma(a, b)    = v;
        Sigma(b, a)    = v;
      }

  // -------------------------------------------------------------------
  // 5. Observation mu (=> D = diag(1/mu)) and the replicate data matrix Y
  //    (n_o x n_r).  Each column y^(k) is an independent mean-zero replicate
  //    (e.g. a per-year summer-average field).  Rows are subselected by
  //    kept_raw so they stay aligned with the observations that were located
  //    inside the domain (identity in DoF mode).
  // -------------------------------------------------------------------
  Eigen::VectorXd mu(n_o);
  {
    // A "Mu override list" (user_index:mu, drop-safe) takes precedence over the
    // per-point mu file: mu(k) is selected by the user_index of the cell that
    // contains observation k (index 0 = global fallback).  This keeps D aligned
    // with the located points even when some raw coordinates are dropped.
    const auto &mu_ovr = prm->mu_override;
    bool        have_mu_override = false;
    for (const double v : mu_ovr)
      if (std::isfinite(v))
        {
          have_mu_override = true;
          break;
        }
    const std::string mu_file = prm->covariance_parameters.observation_mu_file;
    if (have_mu_override)
      {
        const double mu_global =
          (!mu_ovr.empty() && std::isfinite(mu_ovr[0])) ? mu_ovr[0] : 1.0;
        for (unsigned int k = 0; k < n_o; ++k)
          {
            const unsigned int u = obs_ui[k];
            const double       v = (u < mu_ovr.size() && std::isfinite(mu_ovr[u]))
                                     ? mu_ovr[u]
                                     : mu_global;
            mu(k) = v;
          }
      }
    else if (!mu_file.empty())
      {
        if (this_rank == 0)
          {
            std::ifstream in(mu_file);
            AssertThrow(in, ExcMessage("Cannot open observation mu file."));
            for (unsigned int k = 0; k < n_o; ++k)
              AssertThrow(static_cast<bool>(in >> mu(k)),
                          ExcMessage("Too few entries in observation mu file."));
          }
        std::vector<double> muv(mu.data(), mu.data() + n_o);
        muv = Utilities::MPI::broadcast(mpi_communicator, muv, 0);
        mu  = Eigen::Map<Eigen::VectorXd>(muv.data(), n_o);
      }
    else
      mu.setOnes();
  }

  // Replicate matrix Y (n_o x n_r), column-major flattened for broadcast.
  unsigned int        n_r = 1;
  std::vector<double> Yflat; // size n_o * n_r, column-major
  {
    const std::string rep_file =
      prm->covariance_parameters.observation_replicates_file;
    const std::string y_file =
      prm->covariance_parameters.observation_values_file;
    if (!rep_file.empty())
      {
        // rank 0 reads the full raw matrix (one row per raw obs coordinate,
        // whitespace-separated columns = replicates), then subselects the
        // kept rows.
        std::vector<double> flat;
        unsigned int        n_r_read = 0;
        if (this_rank == 0)
          {
            std::ifstream in(rep_file);
            AssertThrow(in, ExcMessage("Cannot open observation replicates "
                                       "file: " +
                                       rep_file));
            std::vector<std::vector<double>> raw;
            std::string                      line;
            while (std::getline(in, line))
              {
                if (line.empty() || line[0] == '#')
                  continue;
                std::istringstream  ss(line);
                std::vector<double> row;
                double              v;
                while (ss >> v)
                  row.push_back(v);
                if (!row.empty())
                  raw.push_back(std::move(row));
              }
            AssertThrow(!raw.empty(),
                        ExcMessage("Empty observation replicates file."));
            n_r_read = raw[0].size();
            for (const auto &row : raw)
              AssertThrow(row.size() == n_r_read,
                          ExcMessage("Ragged observation replicates file."));
            // Y(k, c) = raw[kept_raw[k]][c]; column-major flatten.
            flat.assign(static_cast<size_t>(n_o) * n_r_read, 0.0);
            for (unsigned int k = 0; k < n_o; ++k)
              {
                const int r = kept_raw[k];
                AssertThrow(r >= 0 && static_cast<size_t>(r) < raw.size(),
                            ExcMessage("kept_raw out of range for replicates."));
                for (unsigned int c = 0; c < n_r_read; ++c)
                  flat[static_cast<size_t>(c) * n_o + k] =
                    raw[static_cast<size_t>(r)][c];
              }
          }
        n_r_read = Utilities::MPI::broadcast(mpi_communicator, n_r_read, 0);
        flat     = Utilities::MPI::broadcast(mpi_communicator, flat, 0);
        n_r      = n_r_read;
        Yflat    = std::move(flat);
      }
    else if (!y_file.empty())
      {
        // Legacy single-replicate values file (n_o entries, post-drop order).
        n_r = 1;
        Yflat.assign(n_o, 0.0);
        if (this_rank == 0)
          {
            std::ifstream in(y_file);
            AssertThrow(in, ExcMessage("Cannot open observation values file."));
            for (unsigned int k = 0; k < n_o; ++k)
              AssertThrow(static_cast<bool>(in >> Yflat[k]),
                          ExcMessage("Too few entries in observation values "
                                     "file."));
          }
        Yflat = Utilities::MPI::broadcast(mpi_communicator, Yflat, 0);
      }
    else
      {
        // Deterministic synthetic single replicate (P1 validation).
        n_r = 1;
        Yflat.assign(n_o, 0.0);
        std::mt19937                     rng(12345);
        std::normal_distribution<double> nd(0.0, 1.0);
        for (unsigned int k = 0; k < n_o; ++k)
          Yflat[k] = nd(rng);
      }
  }
  // Map to an n_o x n_r Eigen matrix (column-major matches the flatten).
  Eigen::Map<Eigen::MatrixXd> Y(Yflat.data(), n_o, n_r);
  // First replicate, kept as a plain vector for the single-replicate paths.
  Eigen::VectorXd y = Y.col(0);

  Eigen::VectorXd dscale = mu.cwiseInverse(); // D = diag(1/mu)

  // Effective observation-noise variance sigma_o^2 (the nugget).  If the
  // dimensionless relative nugget eta := sigma_o^2 / mean(mu^{-2}) is set
  // (>= 0), derive it from the located points so it can be estimated scale-
  // freely: sigma_o^2 = eta * mean(mu^{-2}).  Otherwise use sigma_o directly.
  const double mean_mu_inv2 = dscale.squaredNorm() / static_cast<double>(n_o);
  const double eta          = prm->covariance_parameters.relative_nugget_eta;
  const double s2 =
    (eta >= 0.0)
      ? (eta * mean_mu_inv2)
      : (prm->covariance_parameters.sigma_o *
         prm->covariance_parameters.sigma_o);
  AssertThrow(s2 > 0.0, ExcMessage("effective nugget sigma_o^2 must be "
                                   "positive."));

  // -------------------------------------------------------------------
  // 6. Reference marginal covariance C = D Sigma D + sigma_o^2 I (n_o x n_o).
  // -------------------------------------------------------------------
  Eigen::MatrixXd C(n_o, n_o);
  for (unsigned int a = 0; a < n_o; ++a)
    for (unsigned int b = 0; b < n_o; ++b)
      C(a, b) = dscale(a) * Sigma(a, b) * dscale(b);
  for (unsigned int a = 0; a < n_o; ++a)
    C(a, a) += s2;

  Eigen::LLT<Eigen::MatrixXd> lltC(C);
  AssertThrow(lltC.info() == Eigen::Success,
              ExcMessage("Reference C is not SPD."));
  const double logdetC_ref =
    2.0 * lltC.matrixL().nestedExpression().diagonal().array().log().sum();

  // Optional: dump the dense n_o x n_o reference covariance C(theta) so an
  // external MLE driver can draw synthetic replicates y^(k) ~ N(0, C) from a
  // known theta.  Row-major, one row per line; rank 0 only.
  if (this_rank == 0 &&
      !prm->covariance_parameters.reference_covariance_output_file.empty())
    {
      std::ofstream cout_f(
        prm->covariance_parameters.reference_covariance_output_file);
      cout_f << std::setprecision(16);
      for (unsigned int a = 0; a < n_o; ++a)
        {
          for (unsigned int b = 0; b < n_o; ++b)
            cout_f << C(a, b) << (b + 1 < n_o ? ' ' : '\n');
        }
    }
  // Sum of quadratic forms over the n_r independent replicates:
  //   quad_ref = sum_k (y^(k))^T C^{-1} y^(k).
  double quad_ref = 0.0;
  for (unsigned int k = 0; k < n_r; ++k)
    quad_ref += Y.col(k).dot(lltC.solve(Y.col(k)));
  const double twopi     = 2.0 * M_PI;
  const double loglik_ref =
    -0.5 * (n_r * n_o * std::log(twopi) + n_r * logdetC_ref + quad_ref);

  // -------------------------------------------------------------------
  // 6b. [P2b] Dense identity-route validation on the REAL operator A.
  //     Size-guarded (small meshes only).  Reconstruct the free-DoF blocks
  //     A_ff (via matrix-free vmult on unit vectors) and lumped mass M_ff,
  //     then verify the Section 5 determinant identity and Woodbury form
  //        log det C = n_o log sigma_o^2 + log det Q_post - log det Q,
  //        Q      = A M^{-1} A,
  //        Q_post = Q + sigma_o^{-2} P,   P = H_o^T D^2 H_o,
  //        log det Q = 2 log det A - sum_i log m_i,
  //        y^T C^{-1} y = sigma_o^{-2} y^T (y - H~ mhat),
  //        mhat = sigma_o^{-2} Q_post^{-1} H~^T y,   H~ = D H_o,
  //     against the trusted reference (Section 6).  This confirms A / M /
  //     P / H_o are mutually consistent on the actual solver operator
  //     before the TLR Cholesky replaces the dense factorizations of A and
  //     Q_post.
  // -------------------------------------------------------------------
  double logdetC_id = std::numeric_limits<double>::quiet_NaN();
  double logdetQ_id = std::numeric_limits<double>::quiet_NaN();
  double logdetQ_dir = std::numeric_limits<double>::quiet_NaN();
  double logdetA_id = std::numeric_limits<double>::quiet_NaN();
  double quad_id    = std::numeric_limits<double>::quiet_NaN();
  // Fully-TLR path (Algorithm 1): log det C from the distributed matvec
  // assembly of Q_post + TLR Cholesky; quad from TLR triangular solves.
  double logdetC_tlrpath = std::numeric_limits<double>::quiet_NaN();
  double quad_tlrpath    = std::numeric_limits<double>::quiet_NaN();
  bool   id_done    = false;
  const unsigned int kIdMax = 4000;
  // The dense P2b identity/TLR block reconstructs the Nf x Nf free-block
  // operator A_ff via Nf matrix-free vmults (plus several matvec-sketch
  // Q_post routes) purely to VALIDATE the TLR machinery against the reference.
  // It is O(Nf) full-operator applies and dominates the per-evaluation cost.
  // Off by default: the production likelihood is the exact reference value
  // (n_o CG solves + the tiny n_o x n_o Cholesky above), which uses no large
  // dense matrix.  Enable only for validation on small meshes.
  if (prm->covariance_parameters.validate_identity_route && N <= kIdMax)
    {
      // (a) Global free-DoF list.  A DoF's constraint status is only
      //   authoritative on its OWNER: far_field_constraints.is_constrained()
      //   may spuriously report true for a ghost (locally-relevant) DoF that
      //   is actually free on its owner.  Gathering the locally-OWNED
      //   constrained DoFs and taking their union gives the exact constrained
      //   set; every other DoF is free (and carries solution/mass that the
      //   reference Sigma includes).
      std::vector<types::global_dof_index> local_constrained;
      for (const auto i : locally_owned_dofs)
        if (far_field_constraints.is_constrained(i))
          local_constrained.push_back(i);
      const auto gathered_c =
        Utilities::MPI::gather(mpi_communicator, local_constrained, 0);

      std::vector<types::global_dof_index> free_list;
      if (this_rank == 0)
        {
          std::set<types::global_dof_index> constrained;
          for (const auto &chunk : gathered_c)
            constrained.insert(chunk.begin(), chunk.end());
          for (types::global_dof_index i = 0; i < N; ++i)
            if (!constrained.count(i))
              free_list.push_back(i);
          unsigned int n_con_mass = 0;
          for (const auto i : constrained)
            if (m_glob[i] > 1e-14)
              ++n_con_mass;
          std::cerr << "[P2b] constrained=" << constrained.size()
                    << " of which interior(mass>0)=" << n_con_mass << std::endl;
        }
      free_list = Utilities::MPI::broadcast(mpi_communicator, free_list, 0);
      const unsigned int Nf = free_list.size();

      // dense index of a global DoF (-1 if constrained).
      std::vector<int> dense_of(N, -1);
      for (unsigned int c = 0; c < Nf; ++c)
        dense_of[free_list[c]] = static_cast<int>(c);

      // Observation matrix restricted to the free block: H_ff (n_o x Nf),
      // H_ff(k, dense_of[g]) = weight of DoF g in observation k.  All Hrows
      // entries are free (constrained DoFs were dropped during ingestion).
      // P_ff = H_ff^T D^2 H_ff (Nf x Nf, generally NOT diagonal) is the free
      // restriction of P = H_o^T D^2 H_o used in Q_post = Q + sigma_o^{-2} P.
      Eigen::MatrixXd H_ff = Eigen::MatrixXd::Zero(n_o, Nf);
      for (unsigned int k = 0; k < n_o; ++k)
        for (const auto &e : Hrows[k])
          {
            const int oc = dense_of[e.first];
            AssertThrow(oc >= 0,
                        ExcMessage("Observation DoF not in free set."));
            H_ff(k, oc) = e.second;
          }
      Eigen::MatrixXd P_ff = Eigen::MatrixXd::Zero(Nf, Nf);
      {
        // P_ff = H_ff^T diag(dscale^2) H_ff.
        Eigen::MatrixXd DH = dscale.asDiagonal() * H_ff; // n_o x Nf
        P_ff              = DH.transpose() * DH;
      }

      // (b) A_ff via matrix-free vmult on unit vectors e_{free_list[c]}.
      //     vmult is collective, so every rank runs the same Nf sweeps in
      //     lockstep and the dense column is all-reduced to every rank.
      Eigen::MatrixXd                A_ff(Nf, Nf);
      TrilinosWrappers::MPI::Vector  e_src(locally_owned_dofs, mpi_communicator);
      TrilinosWrappers::MPI::Vector  Ae(locally_owned_dofs, mpi_communicator);
      for (unsigned int c = 0; c < Nf; ++c)
        {
          e_src = 0;
          if (locally_owned_dofs.is_element(free_list[c]))
            e_src[free_list[c]] = 1.0;
          e_src.compress(VectorOperation::insert);
          vmult(Ae, e_src);
          std::vector<double> col_local(Nf, 0.0), col_global(Nf, 0.0);
          for (unsigned int r = 0; r < Nf; ++r)
            if (locally_owned_dofs.is_element(free_list[r]))
              col_local[r] = Ae[free_list[r]];
          Utilities::MPI::sum(col_local, mpi_communicator, col_global);
          for (unsigned int r = 0; r < Nf; ++r)
            A_ff(r, c) = col_global[r];
        }
      // A is symmetric; remove tiny asymmetry from the H-matrix product.
      A_ff = (0.5 * (A_ff + A_ff.transpose())).eval();

      // (b') Free-DoF support-point coordinates, gathered to every rank, for
      //      the TLR clustering (KD-tree) of A_ff.  Each free DoF is summed
      //      from its OWNER only (avoids double counting across ghosts).
      std::vector<double> coord_global(static_cast<size_t>(Nf) * dim, 0.0);
      {
        std::map<types::global_dof_index, Point<dim>> sp_map;
        DoFTools::map_dofs_to_support_points(mapping, dof_handler, sp_map);
        std::vector<double> coord_local(static_cast<size_t>(Nf) * dim, 0.0);
        for (unsigned int c = 0; c < Nf; ++c)
          if (locally_owned_dofs.is_element(free_list[c]))
            {
              const auto it = sp_map.find(free_list[c]);
              if (it != sp_map.end())
                for (unsigned int d = 0; d < dim; ++d)
                  coord_local[static_cast<size_t>(c) * dim + d] =
                    it->second[d];
            }
        Utilities::MPI::sum(coord_local, mpi_communicator, coord_global);
      }

      // TLR Cholesky log-det of a dense SPD Nf x Nf matrix Md, clustered by
      // the free-DoF geometry.  H2OPUS's internal last-block padding is
      // corrupted by its TLR Cholesky, so we self-pad to Np = multiple of
      // block_size with DECOUPLED far-away dummy points: their off-diagonal
      // tiles are admissible (rank 0) and the padded block stays an exact SPD
      // identity (log 1 = 0).  Returns 2*sum log(diag of the Cholesky tiles).
      // Rank 0 only (Md is replicated).  This is the Algorithm 1 log-det
      // primitive; the dense Md entry source is later replaced by on-the-fly
      // assembly (A, route i) and matvec sketching (Q_post, route ii).
      auto tlr_logdet = [&](const Eigen::MatrixXd &Md) -> double {
        const int nf_i = static_cast<int>(Nf);
        if (nf_i < 2)
          return std::numeric_limits<double>::quiet_NaN();
        const int block_size = std::min<int>(64, std::max<int>(2, nf_i));
        const int n_block     = (nf_i + block_size - 1) / block_size;
        const int Np          = n_block * block_size;

        std::vector<H2Opus_Real> coord_pad(static_cast<size_t>(Np) * dim, 0.0);
        for (int c = 0; c < nf_i; ++c)
          for (unsigned int d = 0; d < dim; ++d)
            coord_pad[static_cast<size_t>(c) * dim + d] =
              coord_global[static_cast<size_t>(c) * dim + d];
        for (int c = nf_i; c < Np; ++c)
          for (unsigned int d = 0; d < dim; ++d)
            coord_pad[static_cast<size_t>(c) * dim + d] =
              1.0e6 + 1.0e3 * static_cast<H2Opus_Real>(c);

        struct DSet : public H2OpusDataSet<H2Opus_Real>
        {
          const H2Opus_Real *c;
          int                np;
          int                d;
          int    getDimension() const override { return d; }
          size_t getDataSetSize() const override
          {
            return static_cast<size_t>(np);
          }
          H2Opus_Real getDataPoint(size_t idx, int dd) const override
          {
            return c[idx * d + dd];
          }
        } dataset;
        dataset.c  = coord_pad.data();
        dataset.np = Np;
        dataset.d  = dim;

        TH2OpusKDTree<H2Opus_Real, H2OPUS_HWTYPE_CPU> kdtree(&dataset,
                                                            block_size);
        kdtree.buildKDtreeMedianUniformSplit();
        int *imap = kdtree.getIndexMap();

        struct DenseGen
        {
          const Eigen::MatrixXd *A;
          const int             *imap;
          int                    nf;
          inline H2Opus_Real operator()(int i, int j) const
          {
            const int pi = imap[i], pj = imap[j];
            if (pi < nf && pj < nf)
              return (*A)(pi, pj);
            return (pi == pj) ? H2Opus_Real(1) : H2Opus_Real(0);
          }
        } gen;
        gen.A    = &Md;
        gen.imap = imap;
        gen.nf   = nf_i;

        h2opusHandle_t hloc;
        h2opusCreateHandle(&hloc);
        h2opusComputeStream_t st = hloc->getMainStream();

        TTLR_Matrix<H2Opus_Real, H2OPUS_HWTYPE_CPU> tlr(
          Np, H2OpusTLR_Symmetric, block_size, imap, H2OpusTLRTile, st);
        tlr.max_rank = block_size;

        const H2Opus_Real tlr_eps = 1e-11;
        construct_tlr_matrix<H2Opus_Real, DenseGen, H2OPUS_HWTYPE_CPU>(
          tlr, gen, tlr_eps, st);

        TLR_Potrf_Config<H2Opus_Real, H2OPUS_HWTYPE_CPU> config(tlr);
        config.tolerance(tlr_eps);
        config.schur_tolerance(0);
        config.samplingBlockSize(32);
        config.densePBuffers(20);
        config.samplingPBuffers(1.5 * tlr.n_block);
        tlr_potrf<H2Opus_Real, H2OPUS_HWTYPE_CPU>(tlr, config, hloc);

        double    ld = 0.0;
        const int bs = tlr.block_size;
        for (int b = 0; b < tlr.n_block; ++b)
          {
            H2Opus_Real *Ld = tlr.diagonal_block_ptrs[b];
            for (int i = 0; i < bs; ++i)
              ld += std::log(Ld[i + i * bs]);
          }
        h2opusDestroyHandle(hloc);
        return 2.0 * ld;
      };

      // ------------------------------------------------------------------
      //  TLR triangular solve primitive: X = Md^{-1} B via the TLR Cholesky
      //  factor (tlr_potrf + tlr_potrs).  Same self-padding with decoupled
      //  dummy points as tlr_logdet so the padded block stays an exact SPD
      //  identity and does not interfere with the real solve.  Rank 0 only.
      //  Md is the (validation-stage dense) Q_post; B/X are in the original
      //  free-DoF ordering.  This provides the triangular solves for the
      //  Woodbury posterior mean (Section 5, eq. woodbury), refined to
      //  machine accuracy by a few steps of iterative refinement against the
      //  exact operator.
      auto tlr_solve = [&](const Eigen::MatrixXd &Md,
                           const Eigen::MatrixXd &B) -> Eigen::MatrixXd {
        const int nf_i = static_cast<int>(Nf);
        const int nrhs = static_cast<int>(B.cols());
        if (nf_i < 2)
          return Eigen::MatrixXd::Zero(nf_i, nrhs);
        const int block_size = std::min<int>(64, std::max<int>(2, nf_i));
        const int n_block     = (nf_i + block_size - 1) / block_size;
        const int Np          = n_block * block_size;

        std::vector<H2Opus_Real> coord_pad(static_cast<size_t>(Np) * dim, 0.0);
        for (int c = 0; c < nf_i; ++c)
          for (unsigned int d = 0; d < dim; ++d)
            coord_pad[static_cast<size_t>(c) * dim + d] =
              coord_global[static_cast<size_t>(c) * dim + d];
        for (int c = nf_i; c < Np; ++c)
          for (unsigned int d = 0; d < dim; ++d)
            coord_pad[static_cast<size_t>(c) * dim + d] =
              1.0e6 + 1.0e3 * static_cast<H2Opus_Real>(c);

        struct DSet : public H2OpusDataSet<H2Opus_Real>
        {
          const H2Opus_Real *c;
          int                np;
          int                d;
          int    getDimension() const override { return d; }
          size_t getDataSetSize() const override
          {
            return static_cast<size_t>(np);
          }
          H2Opus_Real getDataPoint(size_t idx, int dd) const override
          {
            return c[idx * d + dd];
          }
        } dataset;
        dataset.c  = coord_pad.data();
        dataset.np = Np;
        dataset.d  = dim;

        TH2OpusKDTree<H2Opus_Real, H2OPUS_HWTYPE_CPU> kdtree(&dataset,
                                                            block_size);
        kdtree.buildKDtreeMedianUniformSplit();
        int *imap = kdtree.getIndexMap();

        struct DenseGen
        {
          const Eigen::MatrixXd *A;
          const int             *imap;
          int                    nf;
          inline H2Opus_Real operator()(int i, int j) const
          {
            const int pi = imap[i], pj = imap[j];
            if (pi < nf && pj < nf)
              return (*A)(pi, pj);
            return (pi == pj) ? H2Opus_Real(1) : H2Opus_Real(0);
          }
        } gen;
        gen.A    = &Md;
        gen.imap = imap;
        gen.nf   = nf_i;

        h2opusHandle_t hloc;
        h2opusCreateHandle(&hloc);
        h2opusComputeStream_t st = hloc->getMainStream();

        TTLR_Matrix<H2Opus_Real, H2OPUS_HWTYPE_CPU> tlr(
          Np, H2OpusTLR_Symmetric, block_size, imap, H2OpusTLRTile, st);
        tlr.max_rank = block_size;

        const H2Opus_Real tlr_eps = 1e-11;
        construct_tlr_matrix<H2Opus_Real, DenseGen, H2OPUS_HWTYPE_CPU>(
          tlr, gen, tlr_eps, st);

        TLR_Potrf_Config<H2Opus_Real, H2OPUS_HWTYPE_CPU> config(tlr);
        config.tolerance(tlr_eps);
        config.schur_tolerance(0);
        config.samplingBlockSize(32);
        config.densePBuffers(20);
        config.samplingPBuffers(1.5 * tlr.n_block);
        tlr_potrf<H2Opus_Real, H2OPUS_HWTYPE_CPU>(tlr, config, hloc);

        // RHS in TLR-internal (padded) ordering: position p holds original
        // index imap[p]; real indices carry B, dummy indices carry 0.
        std::vector<H2Opus_Real> xpad(static_cast<size_t>(Np) * nrhs, 0.0);
        for (int p = 0; p < Np; ++p)
          {
            const int orig = imap[p];
            if (orig < nf_i)
              for (int r = 0; r < nrhs; ++r)
                xpad[static_cast<size_t>(p) + static_cast<size_t>(r) * Np] =
                  B(orig, r);
          }

        // X <- (L L^T)^{-1} X  (dummy block is identity -> untouched zeros).
        tlr_potrs<H2Opus_Real, H2OPUS_HWTYPE_CPU>(tlr, nrhs, xpad.data(), Np,
                                                  hloc);

        Eigen::MatrixXd X(nf_i, nrhs);
        for (int p = 0; p < Np; ++p)
          {
            const int orig = imap[p];
            if (orig < nf_i)
              for (int r = 0; r < nrhs; ++r)
                X(orig, r) =
                  xpad[static_cast<size_t>(p) + static_cast<size_t>(r) * Np];
          }
        h2opusDestroyHandle(hloc);
        return X;
      };

      // ------------------------------------------------------------------
      //  Algorithm 1 (Section 5): TLR assembly of Q_post from exact
      //  matrix-vector products.  Q_post is NEVER formed densely here.  The
      //  only inputs are the operator ingredients A, M^{-1} (diagonal) and
      //  the sparse P (diagonal at observation DoFs), through the exact
      //  O(N)/column product
      //        q(V) = A M^{-1} A V + sigma_o^{-2} P V.
      //  Off-diagonal tiles are reconstructed from a single batched sketch
      //  (fixed seeds -> smooth deterministic likelihood), diagonal tiles are
      //  computed deterministically from the tiles of A.  Returns the dense
      //  reconstruction so the log-det primitive (tlr_logdet) and the dense
      //  reference can validate the sketch.  Rank 0 only.
      auto assemble_qpost_sketch =
        [&](const Eigen::MatrixXd &A,
            const Eigen::VectorXd &minv_in,
            const Eigen::MatrixXd &Pmat) -> Eigen::MatrixXd {
        const int nf = static_cast<int>(Nf);
        const int b  = std::min<int>(64, std::max<int>(2, nf));
        const int nb = (nf + b - 1) / b;

        // Cluster the free DoFs geometrically (same KD-tree as tlr_logdet)
        // so the off-diagonal tiles are admissible (low rank).  No padding
        // is needed for the sketch; the last tile is simply partial.
        std::vector<H2Opus_Real> coordN(coord_global.begin(),
                                        coord_global.end());
        struct DSet : public H2OpusDataSet<H2Opus_Real>
        {
          const H2Opus_Real *c;
          int                np;
          int                d;
          int    getDimension() const override { return d; }
          size_t getDataSetSize() const override
          {
            return static_cast<size_t>(np);
          }
          H2Opus_Real getDataPoint(size_t idx, int dd) const override
          {
            return c[idx * d + dd];
          }
        } dataset;
        dataset.c  = coordN.data();
        dataset.np = nf;
        dataset.d  = dim;

        TH2OpusKDTree<H2Opus_Real, H2OPUS_HWTYPE_CPU> kdtree(&dataset, b);
        kdtree.buildKDtreeMedianUniformSplit();
        int *imap = kdtree.getIndexMap(); // permuted position -> original index

        auto tstart = [&](int g) { return g * b; };
        auto tend   = [&](int g) { return std::min((g + 1) * b, nf); };

        // Operator ingredients in the KD-tree ordering.  P_ff is a full
        // (generally non-diagonal) matrix, so it is permuted like A.
        Eigen::MatrixXd Ap(nf, nf), Pp(nf, nf);
        Eigen::VectorXd minv_p(nf);
        for (int p = 0; p < nf; ++p)
          {
            minv_p(p) = minv_in(imap[p]);
            for (int q = 0; q < nf; ++q)
              {
                Ap(p, q) = A(imap[p], imap[q]);
                Pp(p, q) = Pmat(imap[p], imap[q]);
              }
          }

        const int kk = b; // sketch width >= max tile rank -> exact recovery

        // Exact product q(V) = A M^{-1} A V + sigma_o^{-2} P V (two operator
        // applications + one matrix product), in the permuted ordering.
        auto qmat = [&](const Eigen::MatrixXd &V) -> Eigen::MatrixXd {
          Eigen::MatrixXd AV  = minv_p.asDiagonal() * (Ap * V);
          Eigen::MatrixXd out = Ap * AV;
          out += (1.0 / s2) * (Pp * V);
          return out;
        };

        // Line 2-5: sketch every block column with fixed-seed Gaussians.
        std::mt19937_64                        srng(20260727ULL);
        std::normal_distribution<double>       gauss(0.0, 1.0);
        std::vector<Eigen::MatrixXd>           Omega(nb), Yblk(nb);
        for (int j = 0; j < nb; ++j)
          {
            const int       js = tstart(j), bj = tend(j) - js;
            Eigen::MatrixXd Om(bj, kk);
            for (int r = 0; r < bj; ++r)
              for (int c = 0; c < kk; ++c)
                Om(r, c) = gauss(srng);
            Omega[j] = Om;
            Eigen::MatrixXd Vfull = Eigen::MatrixXd::Zero(nf, kk);
            Vfull.block(js, 0, bj, kk) = Om;
            Yblk[j] = qmat(Vfull); // row block i = (Q_post)_{ij} Omega_j
          }

        Eigen::MatrixXd Qp = Eigen::MatrixXd::Zero(nf, nf);

        // Line 6-8: dense diagonal tiles, deterministic from A tiles.
        //   (Q_post)_{jj} = sum_gamma A_{gamma j}^T M_gamma^{-1} A_{gamma j}
        //                   + sigma_o^{-2} P_{jj}.
        for (int j = 0; j < nb; ++j)
          {
            const int       js = tstart(j), bj = tend(j) - js;
            Eigen::MatrixXd Acol = Ap.block(0, js, nf, bj); // A_{:,j}
            Eigen::MatrixXd Djj =
              Acol.transpose() * (minv_p.asDiagonal() * Acol);
            Djj += (1.0 / s2) * Pp.block(js, js, bj, bj);
            Qp.block(js, js, bj, bj) = Djj;
          }

        // Line 9-13: low-rank tiles i>j, one-pass two-sided reconstruction.
        const double eps = 1e-11;
        for (int j = 0; j < nb; ++j)
          {
            const int js = tstart(j), bj = tend(j) - js;
            for (int i = j + 1; i < nb; ++i)
              {
                const int is = tstart(i), bi = tend(i) - is;
                // Y^{(j)}_i = (Q_post)_{ij} Omega_j ;
                // Y^{(i)}_j = (Q_post)_{ij}^T Omega_i  (symmetry).
                Eigen::MatrixXd Yji = Yblk[j].block(is, 0, bi, kk);
                Eigen::MatrixXd Yij = Yblk[i].block(js, 0, bj, kk);

                // W = orth(Y^{(j)}_i): column-pivoted QR truncated at eps.
                Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Yji);
                qr.setThreshold(eps);
                int r = static_cast<int>(qr.rank());
                if (r < 1)
                  continue; // tile numerically zero
                Eigen::MatrixXd W =
                  qr.householderQ() * Eigen::MatrixXd::Identity(bi, r);

                // Z = Y^{(i)}_j (W^T Omega_i)^+  ->  (Q_post)_{ij} = W Z^T.
                Eigen::MatrixXd G      = W.transpose() * Omega[i]; // r x kk
                Eigen::MatrixXd G_pinv =
                  G.completeOrthogonalDecomposition().pseudoInverse();
                Eigen::MatrixXd Z    = Yij * G_pinv;   // bj x r
                Eigen::MatrixXd tile = W * Z.transpose(); // bi x bj

                Qp.block(is, js, bi, bj) = tile;
                Qp.block(js, is, bj, bi) = tile.transpose();
              }
          }

        // Un-permute back to the original free-DoF ordering.
        Eigen::MatrixXd Qout(nf, nf);
        for (int p = 0; p < nf; ++p)
          for (int q = 0; q < nf; ++q)
            Qout(imap[p], imap[q]) = Qp(p, q);
        return Qout;
      };

      // ------------------------------------------------------------------
      //  DISTRIBUTED Algorithm 1: identical sketching math, but the operator
      //  A is applied through the REAL matrix-free, MPI-distributed vmult
      //  (near-field sparse + far-field distributed_hgemv) instead of a dense
      //  reconstruction.  q(V) = A M^{-1} A V + sigma_o^{-2} P V is evaluated
      //  by two distributed operator applications per column, exactly O(N)
      //  each.  This lambda is COLLECTIVE (calls vmult) and MUST be invoked on
      //  every rank in lockstep; every rank ends up with the same replicated
      //  Q_post (fixed sketch seeds + identical reduced data), so the tile
      //  algebra is done redundantly with no extra communication.  minv and
      //  Pmat (= P_ff) are in the ORIGINAL free-DoF ordering.
      auto assemble_qpost_matvec =
        [&](const Eigen::VectorXd &minv,
            const Eigen::MatrixXd &Pmat) -> Eigen::MatrixXd {
        const int nf = static_cast<int>(Nf);
        const int b  = std::min<int>(64, std::max<int>(2, nf));
        const int nb = (nf + b - 1) / b;

        // Apply the real operator A to a block of free-supported vectors.
        // Collective: one distributed vmult per column, reduced to every rank.
        auto apply_A = [&](const Eigen::MatrixXd &V) -> Eigen::MatrixXd {
          const int                     k = static_cast<int>(V.cols());
          Eigen::MatrixXd               AV(nf, k);
          TrilinosWrappers::MPI::Vector e_src(locally_owned_dofs,
                                              mpi_communicator);
          TrilinosWrappers::MPI::Vector Ae(locally_owned_dofs,
                                           mpi_communicator);
          for (int c = 0; c < k; ++c)
            {
              e_src = 0;
              for (int r = 0; r < nf; ++r)
                if (locally_owned_dofs.is_element(free_list[r]))
                  e_src[free_list[r]] = V(r, c);
              e_src.compress(VectorOperation::insert);
              vmult(Ae, e_src);
              std::vector<double> loc(nf, 0.0), glob(nf, 0.0);
              for (int r = 0; r < nf; ++r)
                if (locally_owned_dofs.is_element(free_list[r]))
                  loc[r] = Ae[free_list[r]];
              Utilities::MPI::sum(loc, mpi_communicator, glob);
              for (int r = 0; r < nf; ++r)
                AV(r, c) = glob[r];
            }
          return AV;
        };

        // Exact q(V) = A M^{-1} A V + sigma_o^{-2} P V (two distributed
        // operator applications + one matrix product), original ordering.
        auto qmv = [&](const Eigen::MatrixXd &V) -> Eigen::MatrixXd {
          Eigen::MatrixXd AV   = apply_A(V);
          Eigen::MatrixXd MAV  = minv.asDiagonal() * AV;
          Eigen::MatrixXd AMAV = apply_A(MAV);
          return AMAV + (1.0 / s2) * (Pmat * V);
        };

        // Geometric clustering (same KD-tree as tlr_logdet / dense sketch).
        std::vector<H2Opus_Real> coordN(coord_global.begin(),
                                        coord_global.end());
        struct DSet : public H2OpusDataSet<H2Opus_Real>
        {
          const H2Opus_Real *c;
          int                np;
          int                d;
          int    getDimension() const override { return d; }
          size_t getDataSetSize() const override
          {
            return static_cast<size_t>(np);
          }
          H2Opus_Real getDataPoint(size_t idx, int dd) const override
          {
            return c[idx * d + dd];
          }
        } dataset;
        dataset.c  = coordN.data();
        dataset.np = nf;
        dataset.d  = dim;
        TH2OpusKDTree<H2Opus_Real, H2OPUS_HWTYPE_CPU> kdtree(&dataset, b);
        kdtree.buildKDtreeMedianUniformSplit();
        int *imap = kdtree.getIndexMap(); // permuted position -> original index

        auto tstart = [&](int g) { return g * b; };
        auto tend   = [&](int g) { return std::min((g + 1) * b, nf); };
        const int kk = b;

        // Lines 2-5: sketch every block column (fixed seeds).  Y stored in the
        // original ordering (nf x kk); tile-row blocks gathered by index.
        std::mt19937_64                  srng(20260727ULL);
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::vector<Eigen::MatrixXd>     Omega(nb), Yblk(nb);
        for (int j = 0; j < nb; ++j)
          {
            const int       js = tstart(j), bj = tend(j) - js;
            Eigen::MatrixXd Om(bj, kk);
            for (int r = 0; r < bj; ++r)
              for (int c = 0; c < kk; ++c)
                Om(r, c) = gauss(srng);
            Omega[j] = Om;
            Eigen::MatrixXd Vfull = Eigen::MatrixXd::Zero(nf, kk);
            for (int a = 0; a < bj; ++a)
              Vfull.row(imap[js + a]) = Om.row(a);
            Yblk[j] = qmv(Vfull);
          }

        Eigen::MatrixXd Qp = Eigen::MatrixXd::Zero(nf, nf);

        // Lines 6-8: dense diagonal tiles from the operator applied to E_j.
        for (int j = 0; j < nb; ++j)
          {
            const int       js = tstart(j), bj = tend(j) - js;
            Eigen::MatrixXd Ej = Eigen::MatrixXd::Zero(nf, bj);
            for (int a = 0; a < bj; ++a)
              Ej(imap[js + a], a) = 1.0;
            Eigen::MatrixXd AEj = apply_A(Ej); // A_{:,j}, original ordering
            Eigen::MatrixXd Djj =
              AEj.transpose() * (minv.asDiagonal() * AEj);
            for (int a = 0; a < bj; ++a)
              for (int c = 0; c < bj; ++c)
                Djj(a, c) += (1.0 / s2) * Pmat(imap[js + a], imap[js + c]);
            Qp.block(js, js, bj, bj) = Djj;
          }

        // Lines 9-13: low-rank tiles i>j, one-pass two-sided reconstruction.
        const double eps = 1e-11;
        for (int j = 0; j < nb; ++j)
          {
            const int js = tstart(j), bj = tend(j) - js;
            for (int i = j + 1; i < nb; ++i)
              {
                const int       is = tstart(i), bi = tend(i) - is;
                Eigen::MatrixXd Yji(bi, kk), Yij(bj, kk);
                for (int a = 0; a < bi; ++a)
                  Yji.row(a) = Yblk[j].row(imap[is + a]);
                for (int a = 0; a < bj; ++a)
                  Yij.row(a) = Yblk[i].row(imap[js + a]);

                Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(Yji);
                qr.setThreshold(eps);
                int r = static_cast<int>(qr.rank());
                if (r < 1)
                  continue;
                Eigen::MatrixXd W =
                  qr.householderQ() * Eigen::MatrixXd::Identity(bi, r);
                Eigen::MatrixXd G      = W.transpose() * Omega[i];
                Eigen::MatrixXd G_pinv =
                  G.completeOrthogonalDecomposition().pseudoInverse();
                Eigen::MatrixXd Z    = Yij * G_pinv;
                Eigen::MatrixXd tile = W * Z.transpose();

                Qp.block(is, js, bi, bj) = tile;
                Qp.block(js, is, bj, bi) = tile.transpose();
              }
          }

        Eigen::MatrixXd Qout(nf, nf);
        for (int p = 0; p < nf; ++p)
          for (int q = 0; q < nf; ++q)
            Qout(imap[p], imap[q]) = Qp(p, q);
        return Qout;
      };

      // (c) Lumped mass on the free block (global row-sum of the FE mass),
      //     reusing the global lumped vector m_glob from Section 4.
      Eigen::VectorXd m_ff(Nf);
      bool            m_ok = (Nf > 0);
      for (unsigned int c = 0; c < Nf; ++c)
        {
          m_ff(c) = m_glob[free_list[c]];
          if (m_ff(c) <= 1e-14)
            m_ok = false;
        }

      // (d) Determinant identity + Woodbury form.
      Eigen::LLT<Eigen::MatrixXd> lltA(A_ff);
      if (m_ok && lltA.info() == Eigen::Success)
        {
          logdetA_id =
            2.0 *
            lltA.matrixL().nestedExpression().diagonal().array().log().sum();

          // (d.1) [P2b-TLR] TLR Cholesky log-det of the REAL operator A_ff,
          //   using the DoF geometry for clustering and the validated dense
          //   A_ff as the entry source.  Proves the hand-rolled TLR log-det
          //   (2 * sum log of diagonal Cholesky tiles) reproduces the dense
          //   log det A on the actual solver operator before the entry source
          //   is replaced by on-the-fly assembly (route i) and the
          //   matvec-sketch Q_post (Algorithm 1, route ii).
          double logdetA_tlr = std::numeric_limits<double>::quiet_NaN();
          if (this_rank == 0 && Nf >= 2)
            {
              logdetA_tlr = tlr_logdet(A_ff);
              std::cerr << "[P2b-TLR] logdetA dense = " << std::setprecision(12)
                        << logdetA_id << "  TLR = " << logdetA_tlr
                        << "  abs diff = "
                        << std::abs(logdetA_tlr - logdetA_id) << std::endl;
            }

          const Eigen::VectorXd minv = m_ff.cwiseInverse();
          const Eigen::MatrixXd Q =
            A_ff * minv.asDiagonal() * A_ff; // Q = A M^{-1} A

          logdetQ_id = 2.0 * logdetA_id - m_ff.array().log().sum();
          Eigen::LLT<Eigen::MatrixXd> lltQ(Q);
          if (lltQ.info() == Eigen::Success)
            logdetQ_dir =
              2.0 *
              lltQ.matrixL().nestedExpression().diagonal().array().log().sum();

          // Diagnostic: does A_ff / M_ff reproduce the solve-based Sigma?
          //   Sigma_id = H_o Q^{-1} H_o^T should equal Sigma (Section 4).
          if (this_rank == 0)
            {
              const Eigen::MatrixXd Qinv = Q.inverse();
              const Eigen::MatrixXd Sig_id =
                H_ff * Qinv * H_ff.transpose(); // n_o x n_o
              double sig_abs = 0.0, sig_rel = 0.0;
              for (unsigned int a = 0; a < n_o; ++a)
                for (unsigned int b = 0; b < n_o; ++b)
                  {
                    const double d = std::abs(Sig_id(a, b) - Sigma(a, b));
                    sig_abs        = std::max(sig_abs, d);
                    sig_rel = std::max(sig_rel,
                                       d / std::max(std::abs(Sigma(a, b)),
                                                    1e-300));
                  }
              std::cerr << "[P2b] max|Sigma_id - Sigma| abs = " << sig_abs
                        << " rel = " << sig_rel
                        << "  (Sigma00=" << Sigma(0, 0)
                        << " Sid00=" << Sig_id(0, 0) << ")" << std::endl;
            }

          // Q_post = Q + sigma_o^{-2} P,  P = H_o^T D^2 H_o (P_ff on the free
          //   block; generally non-diagonal for interpolation observations).
          Eigen::MatrixXd Qpost = Q + (1.0 / s2) * P_ff;

          // (d.mv) DISTRIBUTED Algorithm 1: assemble Q_post from the REAL
          //   matrix-free operator via distributed vmult sketches (COLLECTIVE:
          //   every rank runs the same operator applications in lockstep).  No
          //   dense A is used here; Q_post is reached only through exact O(N)
          //   products.  Replicated on every rank; compared on rank 0.
          const Eigen::MatrixXd Qpost_mv =
            (Nf >= 2) ? assemble_qpost_matvec(minv, P_ff)
                      : Eigen::MatrixXd();

          Eigen::LLT<Eigen::MatrixXd> lltQp(Qpost);
          if (lltQp.info() == Eigen::Success)
            {
              const double logdetQpost =
                2.0 * lltQp.matrixL()
                        .nestedExpression()
                        .diagonal()
                        .array()
                        .log()
                        .sum();
              logdetC_id =
                n_o * std::log(s2) + logdetQpost - logdetQ_id;

              // (d.2) [P2b-TLR] Full logdetC via TLR: factor Q_post with the
              //   TLR Cholesky and combine with the cheap identity
              //   log det Q = 2 log det A_tlr - sum log m.  Compares against
              //   both the dense identity route and the trusted reference.
              if (this_rank == 0 && Nf >= 2 && std::isfinite(logdetA_tlr))
                {
                  const double logdetQpost_tlr = tlr_logdet(Qpost);
                  const double logdetQ_tlr =
                    2.0 * logdetA_tlr - m_ff.array().log().sum();
                  const double logdetC_tlr =
                    n_o * std::log(s2) + logdetQpost_tlr - logdetQ_tlr;
                  std::cerr << "[P2b-TLR] logdetQpost dense = "
                            << std::setprecision(12) << logdetQpost
                            << "  TLR = " << logdetQpost_tlr << "  abs diff = "
                            << std::abs(logdetQpost_tlr - logdetQpost)
                            << std::endl;
                  std::cerr << "[P2b-TLR] logdetC ref = " << logdetC_ref
                            << "  dense-id = " << logdetC_id
                            << "  TLR = " << logdetC_tlr << "  |TLR-ref| = "
                            << std::abs(logdetC_tlr - logdetC_ref) << std::endl;

                  // (d.3) [P2b-SKETCH] Algorithm 1: assemble Q_post from exact
                  //   matvec sketches (never forming it densely), then take its
                  //   log-det via the same TLR primitive.  Validates the
                  //   sketching reconstruction + diagonal-tile products against
                  //   the true dense Q_post and the trusted reference.
                  const Eigen::MatrixXd Qpost_sketch =
                    assemble_qpost_sketch(A_ff, minv, P_ff);
                  const double sketch_err =
                    (Qpost_sketch - Qpost).cwiseAbs().maxCoeff();
                  const double logdetQpost_sk = tlr_logdet(Qpost_sketch);
                  const double logdetC_sk =
                    n_o * std::log(s2) + logdetQpost_sk - logdetQ_tlr;
                  std::cerr << "[P2b-SKETCH] max|Qpost_sketch - Qpost| = "
                            << sketch_err << std::endl;
                  std::cerr << "[P2b-SKETCH] logdetQpost sketch = "
                            << logdetQpost_sk << "  |sketch-dense| = "
                            << std::abs(logdetQpost_sk - logdetQpost)
                            << std::endl;
                  std::cerr << "[P2b-SKETCH] logdetC ref = " << logdetC_ref
                            << "  sketch = " << logdetC_sk << "  |sketch-ref| = "
                            << std::abs(logdetC_sk - logdetC_ref) << std::endl;

                  // (d.mv) [P2b-MV] DISTRIBUTED assembly: Q_post reached only
                  //   through the real matrix-free vmult (near-field sparse +
                  //   far-field distributed_hgemv), no dense A anywhere.  This
                  //   is the production sketch; validate it reproduces the true
                  //   dense Q_post and the reference log-det.
                  const double mv_err =
                    (Qpost_mv - Qpost).cwiseAbs().maxCoeff();
                  const double logdetQpost_mv = tlr_logdet(Qpost_mv);
                  const double logdetC_mv =
                    n_o * std::log(s2) + logdetQpost_mv - logdetQ_tlr;
                  std::cerr << "[P2b-MV] max|Qpost_mv - Qpost| = " << mv_err
                            << std::endl;
                  std::cerr << "[P2b-MV] logdetQpostr mv = " << logdetQpost_mv
                            << "  |mv-dense| = "
                            << std::abs(logdetQpost_mv - logdetQpost)
                            << std::endl;
                  std::cerr << "[P2b-MV] logdetC ref = " << logdetC_ref
                            << "  mv = " << logdetC_mv << "  |mv-ref| = "
                            << std::abs(logdetC_mv - logdetC_ref) << std::endl;

                  // Fully-TLR log det C for the production likelihood path.
                  logdetC_tlrpath = logdetC_mv;

                  // (d.4) [P2b-SOLVE] Woodbury posterior mean via TLR
                  //   triangular solves + iterative refinement against the
                  //   exact operator (Section 5).  m_hat = sigma_o^{-2}
                  //   Q_post^{-1} Hty; the compression tolerance affects only
                  //   the log-det because each solve is refined with the exact
                  //   product Q_post * m (here the dense Qpost stands in for
                  //   the exact matvec; production uses q(V)).  Summed over all
                  //   n_r replicates (independent years share C(theta)).
                  double quad_tlr    = 0.0;
                  double ir_res0_max = 0.0, ir_res_max = 0.0;
                  for (unsigned int rr = 0; rr < n_r; ++rr)
                    {
                      const Eigen::VectorXd ycol = Y.col(rr);
                      const Eigen::VectorXd Hty =
                        H_ff.transpose() * (dscale.asDiagonal() * ycol);
                      Eigen::VectorXd mtlr =
                        tlr_solve(Qpost_sketch, Hty); // ~Q_post^{-1} Hty
                      ir_res0_max =
                        std::max(ir_res0_max, (Hty - Qpost * mtlr).norm());
                      for (int it = 0; it < 3; ++it)
                        {
                          const Eigen::VectorXd r = Hty - Qpost * mtlr; // exact
                          mtlr += tlr_solve(Qpost_sketch, r);
                        }
                      ir_res_max =
                        std::max(ir_res_max, (Hty - Qpost * mtlr).norm());
                      mtlr *= (1.0 / s2);
                      const Eigen::VectorXd Hm =
                        dscale.asDiagonal() * (H_ff * mtlr);
                      quad_tlr += (1.0 / s2) * ycol.dot(ycol - Hm);
                    }
                  std::cerr << "[P2b-SOLVE] iter-refine residual "
                            << ir_res0_max << " -> " << ir_res_max << std::endl;
                  std::cerr << "[P2b-SOLVE] quad ref = " << quad_ref
                            << "  TLR = " << quad_tlr << "  |TLR-ref| = "
                            << std::abs(quad_tlr - quad_ref) << std::endl;

                  // Fully-TLR quadratic form for the production likelihood.
                  quad_tlrpath = quad_tlr;
                }

              // Woodbury quadratic form (dense identity route), summed over
              //   all n_r replicates.
              double quad_sum = 0.0;
              for (unsigned int rr = 0; rr < n_r; ++rr)
                {
                  const Eigen::VectorXd ycol = Y.col(rr);
                  const Eigen::VectorXd Hty =
                    H_ff.transpose() * (dscale.asDiagonal() * ycol);
                  const Eigen::VectorXd mhat = (1.0 / s2) * lltQp.solve(Hty);
                  const Eigen::VectorXd Hm =
                    dscale.asDiagonal() * (H_ff * mhat);
                  quad_sum += (1.0 / s2) * ycol.dot(ycol - Hm);
                }
              quad_id = quad_sum;
              id_done = true;
            }
        }

      pcout << std::setprecision(12);
      pcout << "   [loglik] identity route Nf(free) = " << Nf << std::endl;
    }

  // Lumped-mass diagnostics (interior DoFs) for the P2 identity route.
  double       m_min = std::numeric_limits<double>::max();
  double       m_max = 0.0;
  unsigned int n_pos = 0;
  for (types::global_dof_index i = 0; i < N; ++i)
    if (locally_owned_dofs.is_element(i) && m_lumped_local[i] > 1e-14)
      {
        m_min = std::min(m_min, m_lumped_local[i]);
        m_max = std::max(m_max, m_lumped_local[i]);
        ++n_pos;
      }
  m_min = Utilities::MPI::min(m_min, mpi_communicator);
  m_max = Utilities::MPI::max(m_max, mpi_communicator);
  n_pos = Utilities::MPI::sum(n_pos, mpi_communicator);

  pcout << std::setprecision(12);
  pcout << "   [loglik] n_o = " << n_o << " sigma_o = " << std::sqrt(s2)
        << " (eta = " << (eta >= 0.0 ? eta : (s2 / mean_mu_inv2))
        << ", mean_mu_inv2 = " << mean_mu_inv2 << ")" << std::endl;
  pcout << "   [loglik] lumped interior mass in [" << m_min << ", " << m_max
        << "] over " << n_pos << " DoFs" << std::endl;
  pcout << "   [loglik] logdetC_ref = " << logdetC_ref
        << "  quad_ref = " << quad_ref << "  loglik_ref = " << loglik_ref
        << std::endl;
  if (id_done)
    {
      const double loglik_id =
        -0.5 * (n_r * n_o * std::log(twopi) + n_r * logdetC_id + quad_id);
      pcout << "   [loglik] identity route: logdetA = " << logdetA_id
            << "  logdetQ(id) = " << logdetQ_id
            << "  logdetQ(dir) = " << logdetQ_dir << std::endl;
      pcout << "   [loglik] logdetC_id  = " << logdetC_id
            << "  quad_id  = " << quad_id << "  loglik_id  = " << loglik_id
            << std::endl;
      pcout << "   [loglik] |logdetC_id - logdetC_ref| = "
            << std::abs(logdetC_id - logdetC_ref)
            << "  |quad_id - quad_ref| = " << std::abs(quad_id - quad_ref)
            << "  |logdetQ id-dir| = "
            << std::abs(logdetQ_id - logdetQ_dir) << std::endl;
    }
  else
    pcout << "   [loglik] identity route SKIPPED (N > guard or not SPD)"
          << std::endl;

  // Broadcast the fully-TLR path results (computed on rank 0) to all ranks
  // and report the TLR log-likelihood — the production Section 5 evaluation.
  logdetC_tlrpath =
    Utilities::MPI::broadcast(mpi_communicator, logdetC_tlrpath, 0);
  quad_tlrpath = Utilities::MPI::broadcast(mpi_communicator, quad_tlrpath, 0);
  const bool tlr_done =
    std::isfinite(logdetC_tlrpath) && std::isfinite(quad_tlrpath);
  double loglik_tlr = std::numeric_limits<double>::quiet_NaN();
  if (tlr_done)
    {
      loglik_tlr =
        -0.5 * (n_r * n_o * std::log(twopi) + n_r * logdetC_tlrpath +
                quad_tlrpath);
      pcout << "   [loglik] TLR path: logdetC_tlr = " << logdetC_tlrpath
            << "  quad_tlr = " << quad_tlrpath << "  loglik_tlr = "
            << loglik_tlr << std::endl;
      pcout << "   [loglik] |loglik_tlr - loglik_ref| = "
            << std::abs(loglik_tlr - loglik_ref) << std::endl;
    }

  if (this_rank == 0)
    {
      std::ofstream out(prm->covariance_parameters.likelihood_output_file);
      out << std::setprecision(14);
      out << "# Section 5 log-likelihood — trusted reference target\n";
      out << "N " << N << "\nn_o " << n_o << "\n";
      out << "sigma_o " << std::sqrt(s2) << "\n";
      out << "nugget_s2 " << s2 << "\n";
      out << "relative_nugget_eta "
          << (eta >= 0.0 ? eta : (s2 / mean_mu_inv2)) << "\n";
      out << "mean_mu_inv2 " << mean_mu_inv2 << "\n";
      out << "lumped_interior_mass_min " << m_min << "\n";
      out << "lumped_interior_mass_max " << m_max << "\n";
      out << "logdetC_ref " << logdetC_ref << "\n";
      out << "quad_ref " << quad_ref << "\n";
      out << "loglik_ref " << loglik_ref << "\n";
      if (id_done)
        {
          const double loglik_id =
            -0.5 * (n_r * n_o * std::log(twopi) + n_r * logdetC_id + quad_id);
          out << "logdetA_id " << logdetA_id << "\n";
          out << "logdetQ_id " << logdetQ_id << "\n";
          out << "logdetQ_dir " << logdetQ_dir << "\n";
          out << "logdetC_id " << logdetC_id << "\n";
          out << "quad_id " << quad_id << "\n";
          out << "loglik_id " << loglik_id << "\n";
        }
      if (tlr_done)
        {
          out << "logdetC_tlr " << logdetC_tlrpath << "\n";
          out << "quad_tlr " << quad_tlrpath << "\n";
          out << "loglik_tlr " << loglik_tlr << "\n";
        }
      pcout << "Wrote reference log-likelihood to "
            << prm->covariance_parameters.likelihood_output_file << std::endl;
    }
}


template <int dim>
MGSimplexNestedTransfer<dim>::MGSimplexNestedTransfer()
{}


template <int dim>
void
MGSimplexNestedTransfer<dim>::clear()
{
  prolongation_matrices.resize(0);
}


template <int dim>
void
MGSimplexNestedTransfer<dim>::build(
  MGLevelObject<MPIVariableOrder<dim>> &mg_problem)
{
  // The level triangulations are built and partitioned independently, so the
  // parent of a locally owned fine cell may live on another rank.  deal.II's
  // global-coarsening transfer handles this with its own communication, so
  // the transfer is correct for any number of MPI ranks and any level count.
  min_level = mg_problem.min_level();
  max_level = mg_problem.max_level();
  const unsigned int n_levels = mg_problem.n_levels();

  constraints.resize(n_levels);
  gc_owned.resize(n_levels);
  gc_relevant.resize(n_levels);
  level_owned_dofs.resize(min_level, max_level); // used by copy_to_mg()
  for (unsigned int level = min_level; level <= max_level; ++level)
    {
      level_owned_dofs[level] = mg_problem[level].get_locally_owned_dofs();
      constraints[level - min_level] =
        std::make_shared<AffineConstraints<double>>(
          mg_problem[level].get_locally_relevant_dofs());
      constraints[level - min_level]->copy_from(
        mg_problem[level].get_constraints());
      gc_owned[level - min_level]    = mg_problem[level].get_locally_owned_dofs();
      gc_relevant[level - min_level] = mg_problem[level].get_locally_relevant_dofs();
    }
  gc_comm = mg_problem[min_level].get_mpi_communicator();

  gc_transfers.resize(n_levels - 1);
  gc_nested.assign(n_levels - 1, false);
  prolongation_matrices.assign(n_levels - 1, nullptr);
  restriction_matrices.clear();
  gc_mappings.resize(2 * (n_levels - 1));
  for (unsigned int level = min_level; level < max_level; ++level)
    {
      auto       &fine_op   = mg_problem[level + 1];
      auto       &coarse_op = mg_problem[level];
      const auto &fine_tria = fine_op.get_dof_handler().get_triangulation();
      const auto &coarse_tria =
        coarse_op.get_dof_handler().get_triangulation();

      // Nested (geometric) transfer only if the fine level is a global
      // refinement of the coarse one.  Graded meshes are regenerated at every
      // level and are not nested; the same holds whenever the base meshes
      // differ.  The criterion is based on global quantities, so all ranks
      // take the same branch.
      bool nested =
        (fine_tria.n_global_coarse_cells() ==
         coarse_tria.n_global_coarse_cells()) &&
        (fine_tria.n_global_levels() == coarse_tria.n_global_levels() + 1);
      const auto prm = fine_op.get_parameters();
      if (prm->triangulation_parameters.use_graded_mesh)
        nested = false;

      std::shared_ptr<MGTwoLevelTransferBase<DVec>> t;
      if (nested)
        {
          auto g = std::make_shared<MGTwoLevelTransfer<dim, DVec>>();
          g->reinit_geometric_transfer(fine_op.get_dof_handler(),
                                       coarse_op.get_dof_handler(),
                                       fine_op.get_constraints(),
                                       coarse_op.get_constraints());
          t = g;
        }
      else
        {
          // Non-nested (regenerated, e.g. graded) level meshes.  deal.II's
          // MGTwoLevelTransferNonNested returned wrong values on graded meshes
          // (verified against direct point evaluation), so we assemble the
          // interpolation matrix ourselves: row i (a free fine DoF with
          // support point x_i) holds the coarse basis functions evaluated at
          // x_i.  Restriction is its exact transpose, which keeps the V-cycle
          // symmetric.
          const auto &fdh        = fine_op.get_dof_handler();
          const auto &cdh        = coarse_op.get_dof_handler();
          const auto &fine_owned = fine_op.get_locally_owned_dofs();
          const auto &coarse_own = coarse_op.get_locally_owned_dofs();
          const auto &fcst       = fine_op.get_constraints();
          const auto &ccst       = coarse_op.get_constraints();
          const auto  fmap       = fine_op.get_fe_mapping();
          const auto  cmap       = coarse_op.get_fe_mapping();
          const auto &fe_c       = cdh.get_fe();
          const unsigned int nd  = fe_c.n_dofs_per_cell();
          AssertThrow(nd <= 4,
                      ExcMessage("non-nested transfer: only P1 simplices supported"));

          std::map<types::global_dof_index, Point<dim>> support_points;
          DoFTools::map_dofs_to_support_points(fmap, fdh, support_points);
          std::vector<Point<dim>>              points;
          std::vector<types::global_dof_index> rows;
          for (const auto i : fine_owned)
            if (!fcst.is_constrained(i))
              {
                const auto it = support_points.find(i);
                AssertThrow(it != support_points.end(),
                            ExcMessage("missing support point"));
                points.push_back(it->second);
                rows.push_back(i);
              }

          using Packed = Tensor<1, 8, double>; // 4 DoF indices + 4 weights
          Utilities::MPI::RemotePointEvaluation<dim> rpe(
            typename Utilities::MPI::RemotePointEvaluation<dim>::AdditionalData(
              1e-8, /*enforce_unique_mapping=*/true));
          rpe.reinit(points, cdh.get_triangulation(), cmap);
          const std::function<void(const ArrayView<Packed> &,
                                   const typename Utilities::MPI::
                                     RemotePointEvaluation<dim>::CellData &)>
            evaluate = [&](const ArrayView<Packed> &values,
                           const typename Utilities::MPI::
                             RemotePointEvaluation<dim>::CellData &cell_data) {
              std::vector<types::global_dof_index> idx(nd);
              for (const auto c : cell_data.cell_indices())
                {
                  const auto cell =
                    cell_data.get_active_cell_iterator(c)->as_dof_handler_iterator(cdh);
                  cell->get_dof_indices(idx);
                  const auto unit_points = cell_data.get_unit_points(c);
                  const auto local       = cell_data.get_data_view(c, values);
                  for (unsigned int q = 0; q < unit_points.size(); ++q)
                    {
                      Packed a;
                      for (unsigned int j = 0; j < 4; ++j)
                        {
                          a[j]     = -1.0;
                          a[4 + j] = 0.0;
                        }
                      for (unsigned int j = 0; j < nd; ++j)
                        {
                          // homogeneous coarse constraints (exterior / Dirichlet):
                          // the coarse function vanishes there -> drop the column
                          if (ccst.is_constrained(idx[j]))
                            {
                              const auto *e = ccst.get_constraint_entries(idx[j]);
                              AssertThrow((e == nullptr || e->empty()) &&
                                            !ccst.is_inhomogeneously_constrained(idx[j]),
                                          ExcMessage("non-nested transfer: only "
                                                     "homogeneous zero constraints supported"));
                              continue;
                            }
                          a[j]     = static_cast<double>(idx[j]);
                          a[4 + j] = fe_c.shape_value(j, unit_points[q]);
                        }
                      local[q] = a;
                    }
                }
            };
          const std::vector<Packed> packed =
            rpe.template evaluate_and_process<Packed>(evaluate);
          const auto &ptrs = rpe.get_point_ptrs();

          DynamicSparsityPattern dsp(fdh.n_dofs(), cdh.n_dofs(), fine_owned);
          std::vector<std::vector<std::pair<types::global_dof_index, double>>>
                       entries(rows.size());
          unsigned int n_not_found = 0;
          for (unsigned int k = 0; k < rows.size(); ++k)
            {
              if (ptrs[k + 1] == ptrs[k])
                {
                  ++n_not_found;
                  continue;
                }
              const Packed &a = packed[ptrs[k]];
              for (unsigned int j = 0; j < 4; ++j)
                if (a[j] >= 0.0 && std::abs(a[4 + j]) > 1e-14)
                  {
                    const auto cj =
                      static_cast<types::global_dof_index>(std::llround(a[j]));
                    entries[k].emplace_back(cj, a[4 + j]);
                    dsp.add(rows[k], cj);
                  }
            }
          n_not_found = Utilities::MPI::sum(n_not_found, gc_comm);
          if (n_not_found > 0 && Utilities::MPI::this_mpi_process(gc_comm) == 0)
            std::cout << "Warning: non-nested transfer " << level << "->"
                      << level + 1 << ": " << n_not_found
                      << " fine support points not found in the coarse mesh"
                      << std::endl;
          auto P = std::make_shared<TrilinosWrappers::SparseMatrix>();
          P->reinit(fine_owned, coarse_own, dsp, gc_comm);
          for (unsigned int k = 0; k < rows.size(); ++k)
            for (const auto &e : entries[k])
              P->set(rows[k], e.first, e.second);
          P->compress(VectorOperation::insert);
          prolongation_matrices[level - min_level] = P;
        }
      gc_transfers[level - min_level] = t;
      gc_nested[level - min_level]    = nested;
    }
}


template <int dim>
typename MGSimplexNestedTransfer<dim>::DVec
MGSimplexNestedTransfer<dim>::make_dvec(const unsigned int level) const
{
  return DVec(gc_owned[level - min_level], gc_relevant[level - min_level], gc_comm);
}


template <int dim>
void
MGSimplexNestedTransfer<dim>::to_dvec(const VectorType  &t,
                                      const unsigned int level,
                                      DVec              &d) const
{
  LinearAlgebra::ReadWriteVector<double> rw(gc_owned[level - min_level]);
  rw.import_elements(t, VectorOperation::insert);
  d.import_elements(rw, VectorOperation::insert);
  d.update_ghost_values();
}


template <int dim>
void
MGSimplexNestedTransfer<dim>::from_dvec(const DVec        &d,
                                        const unsigned int level,
                                        VectorType        &t,
                                        const bool         add) const
{
  LinearAlgebra::ReadWriteVector<double> rw(gc_owned[level - min_level]);
  rw.import_elements(d, VectorOperation::insert);
  t.import_elements(rw, add ? VectorOperation::add : VectorOperation::insert);
}


template <int dim>
void
MGSimplexNestedTransfer<dim>::prolongate(const unsigned int to_level,
                                         VectorType        &dst,
                                         const VectorType  &src) const
{
  Assert((to_level - min_level >= 1) &&
           (to_level - min_level <= gc_transfers.size()),
         ExcIndexRange(to_level, 1, gc_transfers.size() + 1));
  if (!gc_nested[to_level - min_level - 1])
    {
      prolongation_matrices[to_level - min_level - 1]->vmult(dst, src);
      return;
    }
  DVec src_d = make_dvec(to_level - 1);
  DVec dst_d = make_dvec(to_level);
  to_dvec(src, to_level - 1, src_d);
  dst_d = 0.0;
  gc_transfers[to_level - min_level - 1]->prolongate_and_add(dst_d, src_d);
  from_dvec(dst_d, to_level, dst, /*add=*/false);
}

template <int dim>
void
MGSimplexNestedTransfer<dim>::restrict_and_add(const unsigned int from_level,
                                               VectorType        &dst,
                                               const VectorType  &src) const
{
  Assert((from_level - min_level >= 1) &&
           (from_level - min_level <= gc_transfers.size()),
         ExcIndexRange(from_level, 1, gc_transfers.size() + 1));
  if (!gc_nested[from_level - min_level - 1])
    {
      prolongation_matrices[from_level - min_level - 1]->Tvmult_add(dst, src);
      return;
    }
  DVec src_d = make_dvec(from_level);
  DVec dst_d = make_dvec(from_level - 1);
  to_dvec(src, from_level, src_d);
  dst_d = 0.0;
  gc_transfers[from_level - min_level - 1]->restrict_and_add(dst_d, src_d);
  from_dvec(dst_d, from_level - 1, dst, /*add=*/true);
}

template <int dim>
void
MGSimplexNestedTransfer<dim>::prolongate_and_add(const unsigned int to_level,
                                                 VectorType        &dst,
                                                 const VectorType  &src) const
{
  VectorType temp;
  temp.reinit(dst, true);
  this->prolongate(to_level, temp, src);
  dst += temp;
  dst.compress(VectorOperation::add);
}



template <int dim>
void
MGSimplexNestedTransfer<dim>::copy_to_mg(const dealii::DoFHandler<dim> &,
                                         dealii::MGLevelObject<VectorType> &dst,
                                         const VectorType &src) const
{
  for (unsigned int level = dst.min_level(); level <= dst.max_level(); ++level)
    {
      dst[level].reinit(level_owned_dofs[level]);

      if (level == dst.max_level())
        dst[level] = src;
      else
        dst[level] = 0;

      dst[level].compress(VectorOperation::insert);
    }
}


template <int dim>
void
MGSimplexNestedTransfer<dim>::copy_from_mg(
  const dealii::DoFHandler<dim> &,
  VectorType                              &dst,
  const dealii::MGLevelObject<VectorType> &src) const
{
  dst = src[src.max_level()];
  dst.compress(VectorOperation::insert);
}


template <int dim>
VOMultigridSolver<dim>::VOMultigridSolver(
  const unsigned int                         min_level,
  const unsigned int                         max_level,
  const std::shared_ptr<TestParameters<dim>> prm)
  : operators(min_level, max_level, prm)
  , min_level(min_level)
  , max_level(max_level)
  , mpi_communicator(MPI_COMM_WORLD)
  , pcout(std::cout, (Utilities::MPI::this_mpi_process(mpi_communicator) == 0))
  , timer(mpi_communicator,
          pcout,
          TimerOutput::summary,
          TimerOutput::cpu_and_wall_times)
  , prm(prm)
{}

template <int dim>
void
VOMultigridSolver<dim>::initialize()
{
  timer.enter_subsection("MG initialize discrete operators");
  for (auto l = max_level; l >= min_level; --l)
    {
      pcout << "Constructing the discrete operator at level " << l << std::endl;
      prm->triangulation_parameters.n_global_refinements = l;
      if (l == 1)
        {
          prm->hmatrix_parameters.leaf_size     = 16;
          prm->fmm_parameters.n_bodies_per_leaf = 32;
        }
      else
        {
          prm->hmatrix_parameters.leaf_size     = 64;
          prm->fmm_parameters.n_bodies_per_leaf = 64;
        }
      operators[l].make_grid();
      operators[l].setup_system();
      operators[l].assemble_system();
      operators[l].get_timer().print_summary();
      pcout << "----------------------------------------------" << std::endl;
    }
  timer.leave_subsection();

  timer.enter_subsection("MG build transfers");
  transfers.build(operators);
  timer.leave_subsection();

  operators[max_level].compute_rhs();

  // Note: the level triangulations and DoF handlers are kept alive; the
  // non-nested (point-evaluation) transfer uses them during every solve.
  for (auto l = max_level - 1; l >= min_level; --l)
    {
      operators[l].get_rhs().clear();
      operators[l].get_solution().clear();
      operators[l].get_serial_dof_handler().clear();
      operators[l].get_serial_triangulation();
    }
  // operators[max_level].get_serial_dof_handler().clear();
  // operators[max_level].get_serial_triangulation().clear();
  // operators[max_level].get_dof_handler().clear();
  // operators[max_level].get_triangulation().clear();
}


template <int dim>
void
VOMultigridSolver<dim>::solve()
{
  using VectorType       = TrilinosWrappers::MPI::Vector;
  using LevelMatrixType  = MPIVariableOrder<dim>;
  using Number           = typename VectorType::value_type;
  using SmootherType     = VOJacobi<LevelMatrixType>;
  using MGTransferType   = MGSimplexNestedTransfer<dim>;
  using PreconditionType = PreconditionMG<dim, VectorType, MGTransferType>;

  // initialize level operators
  mg::Matrix<VectorType> mg_matrix(operators);

  // initialize smoothers
  MGLevelObject<typename SmootherType::AdditionalData> smoother_data(
    min_level, max_level, prm->multigrid_parameters.smoother_parameter);

  std::unique_ptr<
    MGSmootherPrimitivePrecondition<LevelMatrixType, SmootherType, VectorType>>
    mg_smoother;
  mg_smoother =
    std::make_unique<MGSmootherPrimitivePrecondition<LevelMatrixType,
                                                     SmootherType,
                                                     VectorType>>();
  mg_smoother->set_steps(prm->multigrid_parameters.smoother_n_steps);
  mg_smoother->initialize(operators, smoother_data);
  mg_smoother->set_symmetric(true);

  // Initialize coarse-grid solver.
  SolverControl coarse_grid_solver_control(
    prm->multigrid_parameters.coarse_solver_maxiter,
    prm->multigrid_parameters.coarse_solver_abstol,
    false,
    false);
  PreconditionIdentity              precondition_identity;
  PrimitiveVectorMemory<VectorType> coarse_mem;
  SolverCG<VectorType> coarse_grid_solver(coarse_grid_solver_control,
                                          coarse_mem);
  std::unique_ptr<MGCoarseGridBase<VectorType>> mg_coarse;
  mg_coarse =
    std::make_unique<MGCoarseGridIterativeSolver<VectorType,
                                                 SolverCG<VectorType>,
                                                 LevelMatrixType,
                                                 PreconditionIdentity>>(
      coarse_grid_solver, operators[min_level], precondition_identity);

  // Create multigrid object.
  Multigrid<VectorType> mg(mg_matrix,
                           *mg_coarse,
                           transfers,
                           *mg_smoother,
                           *mg_smoother,
                           min_level,
                           max_level);
  if (prm->multigrid_parameters.cycle_type == "w_cycle")
    mg.set_cycle(Multigrid<VectorType>::w_cycle);
  else if (prm->multigrid_parameters.cycle_type == "v_cycle")
    mg.set_cycle(Multigrid<VectorType>::v_cycle);

  // Convert it to a preconditioner.
  PreconditionType preconditioner(operators[max_level].get_dof_handler(),
                                  mg,
                                  transfers);

  // Finally, solve.
  auto       &op       = operators[max_level];
  const auto &rhs      = op.get_rhs();
  auto       &solution = op.get_solution();

  SolverControl solver_control(prm->solver_parameters.maxiter,
                               prm->solver_parameters.abstol);
  PrimitiveVectorMemory<VectorType> mem;

  SolverCG<VectorType> solver(solver_control, mem);

  solver.connect_condition_number_slot([&](double condition_number) {
    pcout << "  Estimated conditioner number : " << condition_number
          << std::endl;
  });
  solver.connect([&](const unsigned int iteration,
                     const double       check_value,
                     const VectorType &) {
    pcout << "Preconditioned CG iterate " << iteration << ": " << check_value
          << std::endl;
    return SolverControl::success;
  });


  // The point-evaluation transfer used on non-nested (e.g. graded) level
  // meshes makes the V-cycle only approximately symmetric, which can stall CG.
  // Use flexible GMRES in that case; nested hierarchies keep CG.
  bool nested_hierarchy = true;
  for (unsigned int l = min_level + 1; l <= max_level; ++l)
    nested_hierarchy = nested_hierarchy && transfers.is_nested(l);
  timer.enter_subsection("MG solve");
  if (nested_hierarchy)
    solver.solve(op, solution, rhs, preconditioner);
  else
    {
      SolverFGMRES<VectorType> fgmres(
        solver_control,
        mem,
        typename SolverFGMRES<VectorType>::AdditionalData(50));
      fgmres.connect([&](const unsigned int iteration,
                         const double       check_value,
                         const VectorType &) {
        pcout << "Preconditioned FGMRES iterate " << iteration << ": "
              << check_value << std::endl;
        return SolverControl::success;
      });
      fgmres.solve(op, solution, rhs, preconditioner);
    }
  timer.leave_subsection();
  pcout << "SOLVE: " << solver_control.last_step()
        << (nested_hierarchy ? " PCG" : " FGMRES")
        << " iterations needed to obtain convergence." << std::endl;
}

template <int dim>
void
VOMultigridSolver<dim>::post_process()
{
  // prm->triangulation_parameters.n_global_refinements = max_level;
  // operators[max_level].make_grid();
  // const auto &fe = operators[max_level].get_fe();
  // operators[max_level].get_dof_handler().distribute_dofs(fe);
  // operators[max_level].output_results();
}


template <int dim>
InverseSpectralFractionalLaplacian<dim>::InverseSpectralFractionalLaplacian(
  const std::shared_ptr<TestParameters<dim>> prm,
  const double                               fractional_power)
  : prm(prm)
  , fractional_power(fractional_power)
{
  const double pi    = numbers::PI;
  const double delta = 0.5 + fractional_power;
  int          n_plus;
  int          n_minus;

  const double quad_spacing = prm->constant_order_parameters.sinc_quad_spacing;

  n_plus = (int)std::ceil(
    pi * pi / (2 * quad_spacing * quad_spacing * (delta - fractional_power)));
  n_minus = (int)std::ceil(
    pi * pi / (4 * fractional_power * quad_spacing * quad_spacing));

  int n_quad_points = n_plus + n_minus + 1;
  sinc_quad_point.resize(n_quad_points);
  sinc_quad_weight.resize(n_quad_points);

  double cs = std::sin(pi * fractional_power) / pi;
  for (int i = -n_minus; i <= n_plus; ++i)
    {
      double y                     = quad_spacing * i;
      sinc_quad_point[i + n_minus] = std::exp(-y / 2);
      sinc_quad_weight[i + n_minus] =
        cs * quad_spacing * std::exp(fractional_power * y);
    }
}


template <int dim>
void
InverseSpectralFractionalLaplacian<dim>::initialize(
  MPIVariableOrder<dim> &problem)
{
  const auto &far_field_matrix = problem.get_far_field_matrix();

  stiffness_matrix.reinit(far_field_matrix);
  mass_matrix.reinit(far_field_matrix);

  const auto &dof_handler        = problem.get_dof_handler();
  const auto &fe                 = dof_handler.get_fe();
  const auto &mapping            = problem.get_fe_mapping();
  const auto &quadrature_formula = problem.get_quadrature();
  constraints.copy_from(problem.get_constraints());

  FEValues<dim> fev(mapping,
                    fe,
                    quadrature_formula,
                    update_values | update_gradients | update_JxW_values);

  stiffness_matrix = 0;
  mass_matrix      = 0;

  const unsigned int n_dofs_per_cell = fe.dofs_per_cell;
  FullMatrix<double> local_mass(n_dofs_per_cell, n_dofs_per_cell);
  FullMatrix<double> local_stiffness(n_dofs_per_cell, n_dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned() && cell->material_id() != 1)
      {
        fev.reinit(cell);

        local_mass      = 0;
        local_stiffness = 0;

        for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
          {
            const double JxW = fev.JxW(q);
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              {
                const double u  = fev.shape_value(i, q);
                const auto   du = fev.shape_grad(i, q);
                for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                  {
                    const double v  = fev.shape_value(j, q);
                    const auto   dv = fev.shape_grad(j, q);

                    local_mass(i, j) += u * v * JxW;
                    local_stiffness(i, j) += du * dv * JxW;
                  }
              }
          }

        std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);
        cell->get_dof_indices(dof_indices);

        for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
          if (!constraints.is_constrained(dof_indices[i]))
            for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
              if (!constraints.is_constrained(dof_indices[j]))
                {
                  stiffness_matrix.add(dof_indices[i],
                                       dof_indices[j],
                                       local_stiffness(i, j));
                  mass_matrix.add(dof_indices[i],
                                  dof_indices[j],
                                  local_mass(i, j));
                }
      }
  stiffness_matrix.compress(VectorOperation::add);
  mass_matrix.compress(VectorOperation::add);
}

template <int dim>
void
InverseSpectralFractionalLaplacian<dim>::vmult(
  dealii::TrilinosWrappers::MPI::Vector       &dst,
  const dealii::TrilinosWrappers::MPI::Vector &src) const
{
  dst = 0;

  TrilinosWrappers::SparseMatrix subsystem;
  subsystem.reinit(mass_matrix);
  TrilinosWrappers::MPI::Vector increment(dst);

  for (unsigned int i = 0; i < sinc_quad_point.size(); ++i)
    {
      subsystem.copy_from(stiffness_matrix);
      subsystem.add(sinc_quad_point[i], mass_matrix);

      increment = 0;
      SolverControl solver_control(prm->solver_parameters.maxiter,
                                   prm->solver_parameters.abstol * 1e-6);
      SolverCG<TrilinosWrappers::MPI::Vector> solver(solver_control);
      solver.solve(subsystem, increment, src, PreconditionIdentity());
      dst.add(sinc_quad_weight[i], increment);
    }
  constraints.distribute(dst);
}


template class MPIVariableOrder<2>;
template class MGSimplexNestedTransfer<2>;
template class VOMultigridSolver<2>;
template class InverseSpectralFractionalLaplacian<2>;
