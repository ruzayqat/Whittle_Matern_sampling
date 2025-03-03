#include "FractionalVO/h2_integral_fractional_laplacian.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/types.h>
#include <deal.II/base/work_stream.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/filtered_iterator.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_direct.h>

#include <deal.II/meshworker/copy_data.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/meshworker/scratch_data.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <h2opus.h>
#include <h2opus/util/kdtree.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/h2opus_wrappers.h"


using namespace dealii;

template <int dim>
FDProblem<dim>::FDProblem(const std::shared_ptr<TestParameters<dim>> prm)
  : prm(prm)
  , fe(1)
  , quadrature_formula(prm->quadrature_rules.far_field_degree, false)
  , dof_handler(triangulation)
  , mapping(FE_SimplexP<dim>(1))
  , far_field_coupling_matrix(prm)
  , timer(std::cout,
          TimerOutput::every_call_and_summary,
          TimerOutput::cpu_and_wall_times)
{}

template <int dim>
void
FDProblem<dim>::make_grid()
{
  timer.enter_subsection("Make grid");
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

  GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, triangulation);

  deallog << "Number of active cells: " << triangulation.n_active_cells()
          << std::endl;
  GridOut       grid_out;
  std::ofstream out("circle.eps");
  grid_out.write_eps(triangulation, out);
  timer.leave_subsection();
}


template <int dim>
void
FDProblem<dim>::setup_system()
{
  timer.enter_subsection("Setup systems");
  dof_handler.distribute_dofs(fe);
  std::cout << "Number of cells: " << triangulation.n_cells() << std::endl;
  std::cout << "Number of degrees of freedom: " << dof_handler.n_dofs()
            << std::endl;

  // Compute the mapping from dof_index to active dof indices (i.e. interior
  // nodes).
  active_dof_index.resize(dof_handler.n_dofs());
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    active_dof_index[i] = 0;
  std::vector<types::global_dof_index> face_local_indices(fe.dofs_per_face);
  std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      cell->get_dof_indices(local_indices);
      if (cell->material_id() == 1)
        {
          for (unsigned int v = 0; v < fe.dofs_per_cell; ++v)
            active_dof_index[local_indices[v]] = numbers::invalid_unsigned_int;
        }
      if (cell->at_boundary())
        {
          for (unsigned int f = 0; f < dim + 1; ++f)
            {
              if (cell->face(f)->at_boundary())
                {
                  cell->face(f)->get_dof_indices(face_local_indices);
                  for (unsigned int i = 0; i < fe.dofs_per_face; ++i)
                    active_dof_index[face_local_indices[i]] =
                      numbers::invalid_unsigned_int;
                }
            }
        }
    }
  n_active_dofs = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        active_dof_index[i] = n_active_dofs;
        n_active_dofs++;
      }
  std::cout << "Number of active degrees of freedom: " << n_active_dofs
            << std::endl;

  // initialize the vectors
  solution.reinit(dof_handler.n_dofs());
  rhs.reinit(dof_handler.n_dofs());

  // initialize the far field matrix
  far_field_constraints.clear();
  DoFTools::make_hanging_node_constraints(dof_handler, far_field_constraints);
  // Check this later
  VectorTools::interpolate_boundary_values(dof_handler,
                                           0,
                                           Functions::ZeroFunction<dim>(),
                                           far_field_constraints);
  far_field_constraints.close();

  DynamicSparsityPattern dsp_far_field(dof_handler.n_dofs());
  DoFTools::make_sparsity_pattern(dof_handler,
                                  dsp_far_field,
                                  far_field_constraints,
                                  false);
  far_field_sp.copy_from(dsp_far_field);

  far_field_matrix.reinit(far_field_sp);

  // initialize the near field matrix;
  near_field_constraints.clear();
  DoFTools::make_hanging_node_constraints(dof_handler, near_field_constraints);
  // Check this later
  VectorTools::interpolate_boundary_values(dof_handler,
                                           0,
                                           Functions::ZeroFunction<dim>(),
                                           near_field_constraints);
  near_field_constraints.close();

  std::vector<std::set<dealii::types::global_dof_index>> patch_2_dof_index =
    GridTools::get_level_two_patch_dof_indices(dof_handler);

  DynamicSparsityPattern dsp_near_field(dof_handler.n_dofs());
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        std::vector<types::global_dof_index> row_indices(1, i);
        std::vector<types::global_dof_index> col_indices(
          patch_2_dof_index[i].begin(), patch_2_dof_index[i].end());
        near_field_constraints.add_entries_local_to_global(row_indices,
                                                           col_indices,
                                                           dsp_near_field,
                                                           false);
      }
  near_field_sp.copy_from(dsp_near_field);
  near_field_matrix.reinit(near_field_sp);
  timer.leave_subsection();

  vertex_to_cell_dof_map =
    GridTools::get_vertex_to_cell_dof_map<dim>(dof_handler);
}


template <int dim>
void
FDProblem<dim>::compute_rhs()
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

      std::vector<unsigned int> active_dof_indices(dofs_per_cell);
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        active_dof_indices[i] = active_dof_index[local_indices[i]];

      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        if (active_dof_indices[i] != numbers::invalid_unsigned_int)
          rhs[local_indices[i]] += cell_rhs[i];
    }
}


template <int dim>
void
FDProblem<dim>::near_field_assemble_system_one_cell(
  const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
  FDAssembler::CellAssemblingScratchData<dim>                  &scratch,
  FDAssembler::PerTaskData<dim>                                &task)
{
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
FDProblem<dim>::near_field_copy_local_to_global(
  const FDAssembler::PerTaskData<dim> &task)
{
  if (task.local_matrix.linfty_norm() < 1e-11)
    return;
  std::vector<unsigned int> active_dof_indices(task.dof_indices.size());
  for (unsigned int i = 0; i < task.dof_indices.size(); ++i)
    active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

  for (unsigned int i = 0; i < task.dof_indices.size(); ++i)
    if (active_dof_indices[i] != numbers::invalid_unsigned_int)
      for (unsigned int j = 0; j < task.dof_indices.size(); ++j)
        if (active_dof_indices[j] != numbers::invalid_unsigned_int)
          {
            near_field_matrix.add(task.dof_indices[i],
                                  task.dof_indices[j],
                                  task.local_matrix(i, j));
            near_field_matrix.add(task.dof_indices[j],
                                  task.dof_indices[i],
                                  task.local_matrix(i, j));
          }
}

template <int dim>
void
FDProblem<dim>::assemble_one_cell(
  const typename DoFHandler<dim>::active_cell_iterator &cell_i,
  FDAssembler::CellAssemblingScratchData<dim> &,
  FDAssembler::PerTaskData<dim> &)
{
  if (cell_i->material_id() == 1)
    return;
  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  FDAssembler::CellAssemblingScratchData<dim> scratch(
    prm, mapping, fe, quadrature_formula, update_flags, cell_i);
  FDAssembler::PerTaskData<dim> task(6);

  std::set<typename DoFHandler<dim>::active_cell_iterator>
    level_one_patch_iterators;
  GridTools::get_level_one_patch<dim>(cell_i,
                                      vertex_to_cell_dof_map,
                                      level_one_patch_iterators);
  for (const auto &cell_j : level_one_patch_iterators)
    {
      near_field_assemble_system_one_cell(cell_j, scratch, task);
      near_field_copy_local_to_global(task);
    }
}

template <int dim>
void
FDProblem<dim>::assemble_system()
{
  timer.enter_subsection("Assemble near-field sparse matrix.");
  // Assemble the near field matrix
  near_field_matrix = 0;
  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  FDAssembler::CellAssemblingScratchData<dim> scratch(
    prm,
    mapping,
    fe,
    quadrature_formula,
    update_flags,
    dof_handler.begin_active());
  FDAssembler::PerTaskData<dim> task(6);

  WorkStream::run(dof_handler.begin_active(),
                  dof_handler.end(),
                  *this,
                  &FDProblem<dim>::assemble_one_cell,
                  &FDProblem<dim>::dummy_copier,
                  scratch,
                  task);
  std::cout << "NF NORM: " << near_field_matrix.frobenius_norm() << std::endl;
  timer.leave_subsection();

  // Build the coupling hmatrix
  timer.enter_subsection("Assemble far-field Hmatrix");

  H2OpusWrappers::PointCloud<dim> point_cloud(triangulation, n_active_dofs);
  TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
    &point_cloud, prm->hmatrix_parameters.leaf_size);
  kdtree.buildKDtreeMedianSplit();

  std::cout << "KDtree Info:\n";
  std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
  std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
  std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
  std::cout << "    Level:    ";
  for (int level = 0; level < kdtree.getDepth(); ++level)
    std::cout << " " << kdtree.getLevelSize(level);
  std::cout << std::endl;

  VariableFD<dim>              generator(dof_handler, quadrature_formula, prm);
  H2OpusBoxCenterAdmissibility admissibility(prm->hmatrix_parameters.eta);
  far_field_coupling_matrix.initialize(
    dof_handler, point_cloud, kdtree, generator, admissibility, true);

  h2opusHandle_t h2opus_handle;
  h2opusCreateHandle(&h2opus_handle);
  H2Opus_Real approx_hmatrix_norm =
    hmatrix_norm<H2Opus_Real, H2OPUS_HWTYPE_CPU>(
      far_field_coupling_matrix.get_hmatrix(), 20, h2opus_handle);

  std::cout << "HMATRIX NORM: " << approx_hmatrix_norm << std::endl;

  h2opusDestroyHandle(h2opus_handle);
  timer.leave_subsection();


  // building the "diagonal"
  // We first initialize the quadrature points for the kernel function

  timer.enter_subsection("Assemble far-field diagonal matrix");

  const Vector<double> rho_densities =
    H2OpusWrappers::compute_kernel_values_on_quad_points(prm,
                                                         dof_handler,
                                                         mapping,
                                                         quadrature_formula);
  AssertDimension(rho_densities.size(),
                  quadrature_formula.size() * triangulation.n_active_cells());
  // Now we are in a position to assemble the matrix
  far_field_matrix = 0;

  MeshWorker::ScratchData<dim>  mw_scratch(mapping,
                                          fe,
                                          quadrature_formula,
                                          update_values | update_JxW_values);
  MeshWorker::CopyData<1, 1, 1> copy(fe.dofs_per_cell);

  auto cell_worker = [&](const auto &cell, auto &scratch, auto &copy) {
    const FEValues<dim> &fev           = scratch.reinit(cell);
    const unsigned int   dofs_per_cell = fev.dofs_per_cell;
    const unsigned int   q_size        = scratch.get_cell_quadrature().size();
    copy.reinit(dofs_per_cell);
    cell->get_dof_indices(copy.local_dof_indices[0]);
    copy.matrices[0] = 0;

    for (unsigned int q = 0; q < q_size; ++q)
      {
        const double JxW         = fev.JxW(q);
        unsigned int index_start = cell->global_active_cell_index() * q_size;

        for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const double U = fev.shape_value(i, q);
            for (unsigned int j = 0; j < dofs_per_cell; ++j)
              {
                const double V = fev.shape_value(j, q);
                copy.matrices[0](i, j) +=
                  U * V * rho_densities[index_start + q] * JxW;
              }
          }
      }
  };

  const auto copier = [&](const auto &c) {
    const unsigned int        dofs_per_cell = c.local_dof_indices[0].size();
    std::vector<unsigned int> active_dof_indices(dofs_per_cell);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      active_dof_indices[i] = this->active_dof_index[c.local_dof_indices[0][i]];

    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      if (active_dof_indices[i] != numbers::invalid_unsigned_int)
        for (unsigned int j = 0; j < dofs_per_cell; ++j)
          if (active_dof_indices[j] != numbers::invalid_unsigned_int)
            {
              far_field_matrix.add(c.local_dof_indices[0][i],
                                   c.local_dof_indices[0][j],
                                   2 * c.matrices[0](i, j));
            }
  };

  const auto filtered_iterator_range =
    filter_iterators(dof_handler.active_cell_iterators(),
                     IteratorFilters::MaterialIdEqualTo(0));

  MeshWorker::mesh_loop(filtered_iterator_range,
                        cell_worker,
                        copier,
                        mw_scratch,
                        copy,
                        MeshWorker::assemble_own_cells);
  std::cout << " far-field norm: " << far_field_matrix.frobenius_norm()
            << std::endl;
  timer.leave_subsection();
}


template <int dim>
void
FDProblem<dim>::solve()
{
  timer.enter_subsection("Solve");
  SolverControl            solver_control(2000, 1e-10);
  SolverCG<Vector<double>> solver(solver_control);
  auto print_condition_number = [&](double condition_number) {
    std::cout << "  Estimated conditioner number : " << condition_number
              << std::endl;
  };
  solver.connect_condition_number_slot(print_condition_number);
  solver.solve(*this, solution, rhs, PreconditionIdentity());
  std::cout << "SOLVE: " << solver_control.last_step()
            << " CG iterations needed to obtain convergence." << std::endl;
  timer.leave_subsection();
}


template <int dim>
void
FDProblem<dim>::output_results() const
{
  DataOut<dim> data_out;
  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(solution, "solution");
  data_out.build_patches(mapping);
  std::ofstream output("h2_fmm_solution.vtk");
  data_out.write_vtk(output);
}


template <int dim>
void
FDProblem<dim>::run()
{
  make_grid();
  setup_system();
  assemble_system();
  std::cout << "  mat norm:  " << far_field_matrix.frobenius_norm()
            << std::endl;
}


template <int dim>
void
FDProblem<dim>::vmult(Vector<double> &dst, const Vector<double> &src) const
{
  AssertDimension(dst.size(), src.size());
  AssertDimension(src.size(), dof_handler.n_dofs());
  for (unsigned int i = 0; i < src.size(); ++i)
    {
      if (active_dof_index[i] == numbers::invalid_unsigned_int &&
          abs(src[i]) > 1e-12)
        Assert(false,
               ExcMessage("The input data vector should be "
                          "zero at non-active components."));
    }

  dst = 0;
  near_field_matrix.vmult(dst, src);
  Vector<double> far_field_temp(src.size());
  far_field_coupling_matrix.vmult(far_field_temp, src);
  far_field_temp *= -2.0;
  dst += far_field_temp;

  far_field_matrix.vmult_add(dst, src);
}


template class FDProblem<2>;
