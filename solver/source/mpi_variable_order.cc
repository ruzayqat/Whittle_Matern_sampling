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
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_vector.h>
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

#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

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
  for (auto cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned() && cell->material_id() == 1)
      {
        std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
        cell->get_dof_indices(dof_indices);
        for (auto ind : dof_indices)
          if (!far_field_constraints.is_constrained(ind))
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
  pcout << "   assemble far-field mass matrix ..\n";
  timer.enter_subsection("Assemble far-field mass matrix");
  // Compute the weighted mass matrix
  std::vector<double> quad_values(triangulation.n_locally_owned_active_cells() *
                                  quadrature_formula.size());
  quad_values = mpi_compute_density_values();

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

              hp_fe_v_left.reinit(cell_left, quad_index, 0, 0);
              hp_fe_v_right.reinit(cell_right, quad_index, 0, 0);

              const auto &fe_v_left  = hp_fe_v_left.get_present_fe_values();
              const auto &fe_v_right = hp_fe_v_right.get_present_fe_values();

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
  // MPI_Barrier(mpi_communicator);
  timer.leave_subsection();


  // Now we assemble the far-field coupling matrix.
  pcout << "   assemble far-field coupling hmatrix ...\n";
  timer.enter_subsection("Assemble far-field coupling Hmatrix.");

  double       run_time      = 0;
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

  VariableFD<dim> generator(serial_dof_handler, quadrature_formula, prm);
  H2OpusBoxEdgeAdmissibility admissibility(prm->hmatrix_parameters.eta);
  distributedH2OpusHandle_t  handle;
  h2opusCreateDistributedHandle(&handle);

  H2OpusWrappers::extend_node_bounding_boxes_by_patches<dim>(
    kdtree, generator.get_vertex_to_cell_map());

  // Make sure the leaf size makes sense
  hmatrix.n = point_cloud.getDataSetSize();
  if (prm->hmatrix_parameters.leaf_size >= hmatrix.n)
    prm->hmatrix_parameters.leaf_size = hmatrix.n;


  buildDistributedBasisTreeStructure(hmatrix.basis_tree,
                                     kdtree,
                                     prm->hmatrix_parameters.n_slices,
                                     handle);
  std::vector<int> level_slices(kdtree.getDepth(),
                                prm->hmatrix_parameters.n_slices);
  H2OpusWrappers::BoxEntryFEMGenerator<VariableFD<dim>, dim> entry_generator(
    serial_dof_handler, generator);
  generateDistributedBasisTreeEntries<
    H2OpusWrappers::BoxEntryFEMGenerator<VariableFD<dim>, dim>>(
    hmatrix.basis_tree,
    kdtree,
    entry_generator,
    prm->hmatrix_parameters.n_slices,
    handle);
  // serial_dof_handler.clear();


  BasisTree complete_tree;
  complete_tree.generateStructureFromKDTree(kdtree, 0, true, kdtree.getDepth());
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

  MPI_Barrier(mpi_communicator);
  run_time += MPI_Wtime();
  pcout << "Hmatrix constructed in " << run_time << "s" << std::endl;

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
  H2Opus_Real hmatrix_norm =
    distributed_hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(hmatrix,
                                                             20,
                                                             handle);
  pcout << "HMATRIX NORM: " << hmatrix_norm << std::endl;
  h2opusDestroyDistributedHandle(handle);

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


  double                                          run_time = 0;
  H2OpusWrappers::SharedQuadraturePointCloud<dim> point_cloud(
    quad_points_and_weights,
    n_quad_points,
    quadrature_formula.size(),
    serial_triangulation);

  const unsigned int n_points = point_cloud.getDataSetSize();
  TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
    &point_cloud, prm->fmm_parameters.n_bodies_per_leaf);
  kdtree.buildKDtreeMedianSplit();

  pcout << "QUAD KDtree Info:\n";
  pcout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
  pcout << "    Dimension: " << kdtree.getDim() << std::endl;
  pcout << "    Depth:     " << kdtree.getDepth() << std::endl;
  pcout << "    Level:    ";
  for (int level = 0; level < kdtree.getDepth(); ++level)
    pcout << " " << kdtree.getLevelSize(level);
  pcout << std::endl;

  VariableQuadFD<dim>        generator(prm);
  H2OpusBoxEdgeAdmissibility admissibility(prm->fmm_parameters.eta);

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
    entry_generator(generator);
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

  MPI_Barrier(mpi_communicator);
  run_time += MPI_Wtime();
  pcout << "Hmatrix constructed in " << run_time << "s" << std::endl;

  double mem[3];
  mem[0] = quadhmatrix.getLocalDenseMemoryUsage();
  mem[1] = quadhmatrix.getLocalLowRankMemoryUsage();
  mem[2] = quadhmatrix.getLocalMemoryUsage();
  mpiErrchk(MPI_Allreduce(
    MPI_IN_PLACE, mem, 3, MPI_DOUBLE_PRECISION, MPI_SUM, mpi_communicator));
  pcout << "quadHmatrix memory usage before compression:" << mem[0]
        << " (dense) " << mem[1] << " (low rank) " << mem[2] << " GB (total)"
        << std::endl;
  H2Opus_Real hmatrix_norm =
    distributed_hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(quadhmatrix,
                                                             20,
                                                             handle);
  pcout << "HMATRIX NORM: " << hmatrix_norm << std::endl;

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

  thrust::host_vector<H2Opus_Real> x(nl), y(nl, 0);
  for (size_t i = 0; i < nl; i++)
    x[i] = point_cloud.get_quadrature_weight(local_index_map[i]);

  distributed_hgemv(
    1.0, quadhmatrix, vec_ptr(x), nl, 0.0, vec_ptr(y), nl, 1, handle);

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
      const unsigned int ind = v_to_d_map.at(local_index_map[i]);
      x[i]                   = relevant_src[ind];
    }

  distributed_hgemv(
    1.0, hmatrix, vec_ptr(x), nl, 0.0, vec_ptr(y), nl, 1, handle);

  TrilinosWrappers::MPI::Vector temp(locally_owned_dofs, mpi_communicator);
  temp = 0;
  std::vector<unsigned int> indices(nl);
  std::vector<double>       values(nl);
  for (unsigned int i = 0; i < nl; ++i)
    {
      const unsigned int ind = v_to_d_map.at(local_index_map[i]);
      indices[i]             = ind;
      values[i]              = y[i];
    }
  temp.set(indices, values);
  temp.compress(VectorOperation::insert);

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
    (prm->solver_parameters.solver_type == "gmres" ? "GMRES" : "CG");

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
  else
    AssertThrow(false, ExcMessage("Unsupported solver type. Use cg or gmres."));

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
  const unsigned int n_levels  = mg_problem.n_levels();
  min_level                    = mg_problem.min_level();
  const unsigned int max_level = mg_problem.max_level();

  unsigned int dofs_per_cell =
    mg_problem[min_level].get_dof_handler().get_fe().dofs_per_cell;

  level_owned_dofs.resize(min_level, max_level);
  sparsity_pattern.resize(min_level, max_level);
  sparsity_pattern_transpose.resize(min_level, max_level);
  prolongation_matrices.resize(n_levels - 1);
  restriction_matrices.resize(n_levels - 1);
  constraints.resize(n_levels);
  for (unsigned int level = min_level; level <= max_level; ++level)
    {
      constraints[level - min_level] =
        std::make_shared<AffineConstraints<double>>(
          mg_problem[level].get_locally_relevant_dofs());
      constraints[level - min_level]->copy_from(
        mg_problem[level].get_constraints());
    }

  auto mpi_communicator = mg_problem[min_level].get_mpi_communicator();
  for (unsigned int level = min_level; level <= max_level; ++level)
    level_owned_dofs[level] = mg_problem[level].get_locally_owned_dofs();

  for (unsigned int level = min_level; level <= max_level - 1; ++level)
    {
      const auto        &coarse_dh = mg_problem[level].get_dof_handler();
      const auto        &refine_dh = mg_problem[level + 1].get_dof_handler();
      const unsigned int m         = refine_dh.n_dofs();
      const unsigned int n         = coarse_dh.n_dofs();

      const auto &owned_dofs = mg_problem[level + 1].get_locally_owned_dofs();
      const auto &coarse_owned_dofs =
        mg_problem[level].get_locally_owned_dofs();
      const auto &relevant_dofs =
        mg_problem[level + 1].get_locally_relevant_dofs();
      const auto &coarse_relevant_dofs =
        mg_problem[level].get_locally_relevant_dofs();

      sparsity_pattern[level].reinit(m, n, relevant_dofs);
      sparsity_pattern_transpose[level].reinit(n, m, coarse_relevant_dofs);

      internal::CellIDTranslator<dim> cell_id_translator(
        refine_dh.get_triangulation().n_global_coarse_cells(),
        refine_dh.get_triangulation().n_global_levels());

      for (const auto &r_cell : refine_dh.active_cell_iterators())
        if (r_cell->is_locally_owned() && r_cell->material_id() != 1)
          {
            std::vector<types::global_dof_index> r_indices(dofs_per_cell);
            r_cell->get_dof_indices(r_indices);

            const auto id_index =
              cell_id_translator.translate(r_cell->parent());
            const auto id = cell_id_translator.to_cell_id(id_index);

            const auto r_to_c_cell =
              coarse_dh.get_triangulation().create_cell_iterator(id);
            {
              const auto c_cell =
                typename DoFHandler<dim>::active_cell_iterator(
                  &coarse_dh.get_triangulation(),
                  r_to_c_cell->level(),
                  r_to_c_cell->index(),
                  &coarse_dh);
              if (!c_cell->is_artificial() && c_cell->material_id() != 1)
                {
                  std::vector<types::global_dof_index> c_indices(dofs_per_cell);
                  c_cell->get_dof_indices(c_indices);

                  for (const auto r_ind : r_indices)
                    for (const auto c_ind : c_indices)
                      {
                        sparsity_pattern[level].add(r_ind, c_ind);
                        sparsity_pattern_transpose[level].add(c_ind, r_ind);
                      }
                }
            }
          }
      SparsityTools::distribute_sparsity_pattern(sparsity_pattern[level],
                                                 owned_dofs,
                                                 mpi_communicator,
                                                 relevant_dofs);
      SparsityTools::distribute_sparsity_pattern(
        sparsity_pattern_transpose[level],
        coarse_owned_dofs,
        mpi_communicator,
        coarse_relevant_dofs);


      sparsity_pattern[level].compress();
      sparsity_pattern_transpose[level].compress();
      prolongation_matrices[level - min_level] =
        std::make_shared<typename TrilinosWrappers::SparseMatrix>();
      restriction_matrices[level - min_level] =
        std::make_shared<typename TrilinosWrappers::SparseMatrix>();
      prolongation_matrices[level - min_level]->reinit(owned_dofs,
                                                       coarse_owned_dofs,
                                                       sparsity_pattern[level],
                                                       mpi_communicator);
      restriction_matrices[level - min_level]->reinit(
        coarse_owned_dofs,
        owned_dofs,
        sparsity_pattern_transpose[level],
        mpi_communicator);
    }

  for (unsigned int level = min_level; level <= max_level - 1; ++level)
    {
      const auto &coarse_dh = mg_problem[level].get_dof_handler();
      const auto &refine_dh = mg_problem[level + 1].get_dof_handler();

      const auto &owned_dofs = mg_problem[level + 1].get_locally_owned_dofs();
      const auto &relevant_dofs =
        mg_problem[level + 1].get_locally_relevant_dofs();

      internal::CellIDTranslator<dim> cell_id_translator(
        refine_dh.get_triangulation().n_global_coarse_cells(),
        refine_dh.get_triangulation().n_global_levels());

      for (const auto &r_cell : refine_dh.active_cell_iterators())
        if (r_cell->is_locally_owned() && r_cell->material_id() != 1)
          {
            std::vector<types::global_dof_index> r_indices(dofs_per_cell);
            r_cell->get_dof_indices(r_indices);

            const auto id_index =
              cell_id_translator.translate(r_cell->parent());
            const auto id = cell_id_translator.to_cell_id(id_index);

            const auto r_to_c_cell =
              coarse_dh.get_triangulation().create_cell_iterator(id);
            {
              const auto c_cell =
                typename DoFHandler<dim>::active_cell_iterator(
                  &coarse_dh.get_triangulation(),
                  r_to_c_cell->level(),
                  r_to_c_cell->index(),
                  &coarse_dh);
              if (!c_cell->is_artificial() && c_cell->material_id() != 1)
                {
                  std::vector<types::global_dof_index> c_indices(dofs_per_cell);
                  c_cell->get_dof_indices(c_indices);

                  const auto cell_prolongation_matrix =
                    MGTools::compute_prolongate_matrix<dim>(r_cell, c_cell);

                  for (unsigned int i = 0; i < r_cell->n_vertices(); ++i)
                    for (unsigned int j = 0; j < c_cell->n_vertices(); ++j)
                      {
                        prolongation_matrices[level - min_level]->set(
                          r_indices[i],
                          c_indices[j],
                          cell_prolongation_matrix(i, j));
                        restriction_matrices[level - min_level]->set(
                            c_indices[j],
                            r_indices[i],
                            cell_prolongation_matrix(i, j));
                      }
                }
            }
          }
      prolongation_matrices[level - min_level]->compress(
        VectorOperation::insert);
      restriction_matrices[level - min_level]->compress(
        VectorOperation::insert);
    }
}



template <int dim>
void
MGSimplexNestedTransfer<dim>::prolongate(const unsigned int to_level,
                                         VectorType        &dst,
                                         const VectorType  &src) const
{
  Assert((to_level - min_level >= 1) &&
           (to_level - min_level <= prolongation_matrices.size()),
         ExcIndexRange(to_level, 1, prolongation_matrices.size() + 1));


  prolongation_matrices[to_level - min_level - 1]->vmult(dst, src);
  dst.compress(VectorOperation::insert);
  // constraints[to_level - min_level]->distribute(dst);
}

template <int dim>
void
MGSimplexNestedTransfer<dim>::restrict_and_add(const unsigned int from_level,
                                               VectorType        &dst,
                                               const VectorType  &src) const
{
  Assert((from_level - min_level >= 1) &&
           (from_level - min_level <= restriction_matrices.size()),
         ExcIndexRange(from_level, 1, restriction_matrices.size() + 1));

  restriction_matrices[from_level - min_level - 1]->vmult_add(dst, src);
  dst.compress(VectorOperation::add);
  // constraints[from_level - min_level - 1]->distribute(dst);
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
  // constraints[to_level - min_level]->distribute(dst);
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

  for (auto l = max_level - 1; l >= min_level; --l)
    {
      operators[l].get_dof_handler().clear();
      operators[l].get_triangulation().clear();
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


  timer.enter_subsection("MG solve");
  solver.solve(op, solution, rhs, preconditioner);
  timer.leave_subsection();

  pcout << "SOLVE: " << solver_control.last_step()
        << " PCG iterations needed to obtain convergence." << std::endl;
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
