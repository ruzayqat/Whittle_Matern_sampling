#include "FractionalVO/mpi_integral_fractional_laplacian.h"

#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/grid_refinement.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <h2opus/distributed/distributed_error_approximation.h>
#include <h2opus/distributed/distributed_h2opus_handle.h>
#include <h2opus/distributed/distributed_hgemv.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/h2opus_wrappers.h"
#include "FractionalVO/variable_kernel.h"
#include <h2opus/distributed/distributed_geometric_construction.cuh>

using namespace dealii;

template <int dim>
MPIFDProblem<dim>::MPIFDProblem(const std::shared_ptr<TestParameters<dim>> prm)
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
{}

template <int dim>
void
MPIFDProblem<dim>::make_grid()
{
  auto serial_grid_generator = [&](Triangulation<dim> &tria_serial) {
    Triangulation<dim> tria_quad;
    GridGenerator::hyper_ball_balanced(tria_quad, Point<dim>(), 1.0);
    tria_quad.refine_global(prm->triangulation_parameters.n_global_refinements);

    // incompatibility: remove all manifold ids
    for (const auto &cell : tria_quad.active_cell_iterators())
      {
        cell->set_manifold_id(numbers::flat_manifold_id);
        for (auto &face : cell->face_iterators())
          face->set_manifold_id(numbers::flat_manifold_id);
        if (cell->center().norm() > 1)
          cell->recursively_set_material_id(1);
      }

    GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, tria_serial);
  };

  auto serial_grid_partitioner = [&](Triangulation<dim> &tria_serial,
                                     const MPI_Comm      mpi_comm,
                                     const unsigned int /* group_size */) {
    const unsigned int n = Utilities::MPI::n_mpi_processes(mpi_comm);
    Assert(n && !(n & (n - 1)),
           ExcMessage("In order to compute with H2Opus, the number of cores"
                      "must be some power of 2."));

    const unsigned int              n_vertices = tria_serial.n_vertices();
    H2OpusWrappers::PointCloud<dim> point_cloud(tria_serial, n_vertices);
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
      &point_cloud, prm->hmatrix_parameters.leaf_size);
    kdtree.buildKDtreeMedianSplit();

    std::vector<unsigned int> vertices_subdomain_ids(n_vertices);
    std::vector<int>          inverse_index_map =
      H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);
    AssertDimension(inverse_index_map.size(), n_vertices);

    unsigned int nv = n_vertices / n;
    for (unsigned int i = 0; i < inverse_index_map.size(); ++i)
      {
        unsigned int id = inverse_index_map[i] / nv;
        if (id < n)
          vertices_subdomain_ids[i] = id;
        else
          vertices_subdomain_ids[i] = n - 1;
      }
    for (const auto &cell : tria_serial.active_cell_iterators())
      {
        unsigned int id0 = vertices_subdomain_ids[cell->vertex_index(0)];
        cell->recursively_set_subdomain_id(id0);
      }
  };
  auto construction_data = TriangulationDescription::Utilities::
    create_description_from_triangulation_in_groups<dim, dim>(
      serial_grid_generator, serial_grid_partitioner, mpi_communicator, 1);
  triangulation.create_triangulation(construction_data);

  // DataOut<dim> data_out;
  // data_out.attach_triangulation(triangulation);
  // Vector<float> subdomain(triangulation.n_active_cells());
  // for (unsigned int i = 0; i < subdomain.size(); ++i)
  //   subdomain(i) = triangulation.locally_owned_subdomain();
  // data_out.add_data_vector(subdomain, "subdomain");

  // data_out.build_patches();
  // data_out.write_vtu_with_pvtu_record("./", "mpi_grid", 0, mpi_communicator);

  serial_grid_generator(serial_triangulation);
  serial_grid_partitioner(serial_triangulation, mpi_communicator, 0);
}

template <int dim>
void
MPIFDProblem<dim>::setup_system()
{
  dof_handler.distribute_dofs(fe);
  pcout << "Number of cells: " << triangulation.n_global_active_cells()
        << std::endl;
  pcout << "Number of degrees of freedom: " << dof_handler.n_dofs()
        << std::endl;

  locally_owned_dofs = dof_handler.locally_owned_dofs();
  DoFTools::extract_locally_relevant_dofs(dof_handler, locally_relevant_dofs);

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
  near_field_constraints.reinit(locally_relevant_dofs);
  DoFTools::make_hanging_node_constraints(dof_handler, near_field_constraints);

  near_field_constraints.close();
  DynamicSparsityPattern dsp_nf(locally_relevant_dofs);
  for (auto &cell_i : dof_handler.active_cell_iterators())
    if (cell_i->is_locally_owned())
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
  near_field_matrix.reinit(locally_owned_dofs,
                           locally_owned_dofs,
                           dsp_nf,
                           mpi_communicator);

  far_field_constraints.clear();
  far_field_constraints.reinit(locally_relevant_dofs);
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
            far_field_constraints.set_inhomogeneity(ind, 0);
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

  far_field_matrix.reinit(locally_owned_dofs,
                          locally_owned_dofs,
                          ff_dsp,
                          mpi_communicator);
  complement_matrix.reinit(locally_owned_dofs,
                           locally_owned_dofs,
                           ff_dsp,
                           mpi_communicator);


  solution.reinit(locally_owned_dofs);
  rhs.reinit(locally_owned_dofs);
  vertex_to_dof_map.resize(dof_handler.n_dofs());

  TrilinosWrappers::MPI::Vector distributed_dof_to_vertex_map(
    locally_owned_dofs, mpi_communicator);
  serial_parallel_cell_index_map.resize(serial_triangulation.n_active_cells(),
                                        numbers::invalid_unsigned_int);


  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  unsigned int       cell_count = 0;

  for (auto cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        std::vector<types::global_dof_index> dof_indices(fe.dofs_per_cell);
        cell->get_dof_indices(dof_indices);
        for (auto cell_serial : serial_dof_handler.active_cell_iterators())
          if (cell_serial->subdomain_id() == rank &&
              cell_serial->center().distance(cell->center()) < 1e-10)
            {
              for (const auto i : cell->vertex_indices())
                for (const auto j : cell_serial->vertex_indices())
                  if (cell->vertex(i).distance(cell_serial->vertex(j)) < 1e-10)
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
  Vector<double> map_vector(distributed_dof_to_vertex_map);
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    {
      unsigned int ind       = (unsigned int)map_vector[i];
      vertex_to_dof_map[ind] = i;
    }
}


template <int dim>
void
MPIFDProblem<dim>::near_field_assemble_system_one_cell(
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
      FDAssembler::cell_shared_cells_assembler(cell_i, scratch, task);
    }
  else
    {
      Assert(false,
             ExcMessage("Vertex-sharing check reaches an impossible case."));
    }
}

template <int dim>
void
MPIFDProblem<dim>::near_field_copy_local_to_global(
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
MPIFDProblem<dim>::assemble_system()
{
  // Assemble the near field matrix
  near_field_matrix = 0;

  for (auto cell_i : dof_handler.active_cell_iterators())
    if (cell_i->is_locally_owned() && cell_i->material_id() != 1)
      {
        UpdateFlags update_flags =
          update_values | update_quadrature_points | update_JxW_values;
        FDAssembler::CellAssemblingScratchData<dim> scratch(
          prm, mapping, fe, quadrature_formula, update_flags, cell_i);
        FDAssembler::PerTaskData<dim> task(6);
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

        for (const auto &cell_j : level_one_patch_iterators)
          {
            near_field_assemble_system_one_cell(cell_j, scratch, task);
            near_field_copy_local_to_global(task);
          }
      }
  near_field_matrix.compress(VectorOperation::add);

  // Now we assemble the far-field coupling matrix.
  MPI_Barrier(mpi_communicator);
  double run_time = 0;
  serial_dof_handler.distribute_dofs(fe);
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
  H2OpusBoxCenterAdmissibility admissibility(prm->hmatrix_parameters.eta);
  distributedH2OpusHandle_t    handle;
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

  inverse_index_map = H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);
  index_map         = H2OpusWrappers::get_kdtree_index_map(kdtree);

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


  // Compute the weighted mass matrix
  std::vector<double> quad_values(triangulation.n_locally_owned_active_cells() *
                                  quadrature_formula.size());
  quad_values = mpi_compute_density_values();

  FEValues<dim> fe_values(mapping,
                          fe,
                          quadrature_formula,
                          update_values | update_JxW_values);
  unsigned int  n_dofs_per_cell = fe.dofs_per_cell;
  far_field_matrix              = 0;
  FullMatrix<double> local_mass(n_dofs_per_cell, n_dofs_per_cell);
  unsigned int       quad_count = 0;
  for (auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        local_mass = 0;

        for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
          {
            const double JxW    = fe_values.JxW(q);
            const double weight = quad_values[quad_count + q];
            for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
              {
                const double u = fe_values.shape_value(i, q);
                for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                  {
                    const double v = fe_values.shape_value(j, q);

                    local_mass(i, j) += u * v * weight * JxW;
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
  far_field_matrix.compress(VectorOperation::add);
}


template <int dim>
std::vector<double>
MPIFDProblem<dim>::mpi_compute_density_values()
{
  unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  // H-matrix for quadrature points
  MPI_Barrier(mpi_communicator);
  double                                    run_time = 0;
  H2OpusWrappers::QuadraturePointCloud<dim> point_cloud(
    serial_dof_handler,
    serial_dof_handler.get_fe(),
    mapping,
    quadrature_formula);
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

  VariableQuadFD<dim>          generator(prm);
  H2OpusBoxCenterAdmissibility admissibility(prm->hmatrix_parameters.eta);

  DistributedHMatrix        quadhmatrix(n_points);
  distributedH2OpusHandle_t handle;
  h2opusCreateDistributedHandle(&handle);
  buildDistributedBasisTreeStructure(quadhmatrix.basis_tree,
                                     kdtree,
                                     prm->hmatrix_parameters.n_slices,
                                     handle);
  std::vector<int> level_slices(kdtree.getDepth(),
                                prm->hmatrix_parameters.n_slices);
  H2OpusWrappers::BoxEntryQuadGenerator<VariableQuadFD<dim>, dim>
    entry_generator(generator);
  generateDistributedBasisTreeEntries<
    H2OpusWrappers::BoxEntryQuadGenerator<VariableQuadFD<dim>, dim>>(
    quadhmatrix.basis_tree,
    kdtree,
    entry_generator,
    prm->hmatrix_parameters.n_slices,
    handle);
  BasisTree complete_tree;
  complete_tree.generateStructureFromKDTree(kdtree, 0, true, kdtree.getDepth());
  buildDistributedHNodeTreeStructure(kdtree,
                                     admissibility,
                                     quadhmatrix.hnodes,
                                     quadhmatrix.basis_tree,
                                     complete_tree,
                                     prm->hmatrix_parameters.leaf_size,
                                     handle);
  generateDistributedHNodeTreeEntries<
    H2OpusWrappers::BoxEntryQuadGenerator<VariableQuadFD<dim>, dim>>(
    entry_generator,
    quadhmatrix.hnodes,
    quadhmatrix.basis_tree,
    kdtree,
    complete_tree,
    prm->hmatrix_parameters.n_slices,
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

  std::vector<int> index_map = H2OpusWrappers::get_kdtree_index_map(kdtree);
  std::vector<int> inverse_index_map =
    H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);

  const auto &quad_weights = point_cloud.get_quadrature_weights();

  const auto  &local_index_map = quadhmatrix.basis_tree.basis_branch.index_map;
  unsigned int nl              = local_index_map.size();
  DistributedHMatrix hm        = quadhmatrix;

  thrust::host_vector<H2Opus_Real> x(nl), y(nl, 0);
  for (size_t i = 0; i < nl; i++)
    x[i] = quad_weights[local_index_map[i]];

  distributed_hgemv(1.0, hm, vec_ptr(x), nl, 0.0, vec_ptr(y), nl, 1, handle);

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

  h2opusDestroyDistributedHandle(handle);

  return quad_values;
}


template <int dim>
void
MPIFDProblem<dim>::assemble_complement()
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
MPIFDProblem<dim>::compute_rhs()
{
  VectorTools::create_right_hand_side(mapping,
                                      dof_handler,
                                      quadrature_formula,
                                      prm->rhs,
                                      rhs,
                                      far_field_constraints);
  rhs.compress(VectorOperation::add);
}


template <int dim>
void
MPIFDProblem<dim>::vmult(TrilinosWrappers::MPI::Vector &dst,
                         TrilinosWrappers::MPI::Vector &src) const
{
  dst = 0;
  near_field_matrix.vmult_add(dst, src);
  far_field_matrix.vmult_add(dst, src);
  complement_matrix.vmult_add(dst, src);

  distributedH2OpusHandle_t handle;
  h2opusCreateDistributedHandle(&handle);
  const auto  &local_index_map = hmatrix.basis_tree.basis_branch.index_map;
  unsigned int nl              = local_index_map.size();
  DistributedHMatrix hm        = hmatrix;

  TrilinosWrappers::MPI::Vector    relevant_src(locally_owned_dofs,
                                             locally_relevant_dofs);
  thrust::host_vector<H2Opus_Real> y(nl, 0), x(nl);
  relevant_src = src;
  for (unsigned int i = 0; i < nl; ++i)
    x[i] = relevant_src[vertex_to_dof_map[local_index_map[i]]];

  distributed_hgemv(1.0, hm, vec_ptr(x), nl, 0.0, vec_ptr(y), nl, 1, handle);

  TrilinosWrappers::MPI::Vector temp(locally_owned_dofs, mpi_communicator);
  temp = 0;
  std::vector<unsigned int> indices(nl);
  std::vector<double>       values(nl);
  for (unsigned int i = 0; i < nl; ++i)
    {
      indices[i] = vertex_to_dof_map[local_index_map[i]];
      values[i]  = y[i];
    }
  temp.set(indices, values);
  temp.compress(VectorOperation::insert);

  temp *= -2.0;
  dst += temp;
  dst.compress(VectorOperation::add);

  far_field_constraints.distribute(dst);
  h2opusDestroyDistributedHandle(handle);
}


template <int dim>
void
MPIFDProblem<dim>::output_results() const
{
  TrilinosWrappers::MPI::Vector locally_relevant_solution(locally_owned_dofs,
                                                          locally_relevant_dofs,
                                                          mpi_communicator);
  locally_relevant_solution = solution;

  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(locally_relevant_solution, "solution");

  Vector<float> subdomain(triangulation.n_active_cells());
  for (unsigned int i = 0; i < subdomain.size(); ++i)
    subdomain(i) = triangulation.locally_owned_subdomain();
  data_out.add_data_vector(subdomain, "subdomain");

  data_out.build_patches(mapping);

  data_out.write_vtu_with_pvtu_record(
    "./", "solution", 0, mpi_communicator, 2, 8);
}


template <int dim>
void
MPIFDProblem<dim>::solve()
{
  solution = 0;
  SolverControl solver_control(dof_handler.n_dofs(), 1e-12);
  SolverCG<TrilinosWrappers::MPI::Vector> solver(solver_control);
  solver.solve(*this, solution, rhs, PreconditionIdentity());
  pcout << "SOLVE: " << solver_control.last_step()
        << " CG iterations needed to obtain convergence." << std::endl;
  far_field_constraints.distribute(solution);
}


template <int dim>
void
MPIFDProblem<dim>::run()
{
  make_grid();
  setup_system();
  compute_rhs();
  assemble_system();
  assemble_complement();
  solve();
  output_results();

  const double power = prm->fractional_power.value(Point<dim>());
  const double coe =
    pow(2, -2. * power) / (std::tgamma(1 + power) * std::tgamma(1 + power));
  std::function<double(const Point<dim> &)> test_sol_function =
    [&coe, &power](const Point<dim> &p) {
      if (p.norm() < 1)
        return coe * pow(1 - p.norm() * p.norm(), power);
      else
        return 0.;
    };

  TrilinosWrappers::MPI::Vector locally_relevant_solution(locally_owned_dofs,
                                                          locally_relevant_dofs,
                                                          mpi_communicator);
  locally_relevant_solution = solution;
  auto sol_function =
    std::make_shared<ScalarFunctionFromFunctionObject<dim>>(test_sol_function);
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
}

template class MPIFDProblem<2>;
