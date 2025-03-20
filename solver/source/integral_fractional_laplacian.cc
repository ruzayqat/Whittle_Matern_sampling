#include "FractionalVO/integral_fractional_laplacian.h"

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/types.h>
#include <deal.II/base/work_stream.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_wedge_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/be_integration.h"
#include "FractionalVO/singular_integral_tools.h"


using namespace dealii;


namespace
{
  std::pair<Tensor<2, 2>, Tensor<2, 2>>
  compute_be_quad_point_vertex(
    std::vector<Point<2>>                              &i_unit,
    std::vector<Point<2>>                              &j_unit,
    std::vector<Point<2>>                              &i_cell,
    std::vector<Point<2>>                              &j_cell,
    const typename DoFHandler<2>::active_cell_iterator &cell_i,
    const typename DoFHandler<2>::active_cell_iterator &cell_j,
    unsigned int                                        i0,
    unsigned int                                        j0)
  {
    Point<2>                  comm_p = cell_i->vertex(i0);
    std::vector<unsigned int> ind_i;
    std::vector<unsigned int> ind_j;
    for (unsigned int d = 0; d < 3; ++d)
      {
        if (i0 != d)
          ind_i.emplace(ind_i.begin(), d);
        if (j0 != d)
          ind_j.emplace_back(d);
      }
    Tensor<2, 2> Bi;
    Tensor<2, 2> Bj;
    Bi[0][0] = cell_i->vertex(ind_i[0])[0] - comm_p[0];
    Bi[1][0] = cell_i->vertex(ind_i[1])[0] - cell_i->vertex(ind_i[0])[0];
    Bi[0][1] = cell_i->vertex(ind_i[0])[1] - comm_p[1];
    Bi[1][1] = cell_i->vertex(ind_i[1])[1] - cell_i->vertex(ind_i[0])[1];

    Bj[0][0] = cell_j->vertex(ind_j[0])[0] - comm_p[0];
    Bj[1][0] = cell_j->vertex(ind_j[1])[0] - cell_j->vertex(ind_j[0])[0];
    Bj[0][1] = cell_j->vertex(ind_j[0])[1] - comm_p[1];
    Bj[1][1] = cell_j->vertex(ind_j[1])[1] - cell_j->vertex(ind_j[0])[1];

    for (unsigned int i = 0; i < i_cell.size(); ++i)
      {
        i_cell[i] = i_unit[i] * Bi + comm_p;
        j_cell[i] = j_unit[i] * Bj + comm_p;
      }
    return std::make_pair(Bi, Bj);
  }

  Tensor<2, 2>
  compute_be_quad_point(
    std::vector<Point<2>>                              &unit_points,
    std::vector<Point<2>>                              &cell_points,
    const typename DoFHandler<2>::active_cell_iterator &cell,
    unsigned int                                        i0)
  {
    std::vector<Point<2>> vertices(3);
    for (unsigned int d = 0; d < 3; ++d)
      {
        vertices[d] = cell->vertex((i0 + d) % 3);
      }
    Tensor<2, 2> B;
    B[0][0] = vertices[1][0] - vertices[0][0];
    B[1][0] = vertices[2][0] - vertices[1][0];
    B[0][1] = vertices[1][1] - vertices[0][1];
    B[1][1] = vertices[2][1] - vertices[1][1];
    for (unsigned int i = 0; i < cell_points.size(); ++i)
      {
        cell_points[i] = unit_points[i] * B + vertices[0];
      }
    return B;
  }

  std::tuple<Tensor<2, 2>, Tensor<2, 2>, Point<2>>
  compute_be_quad_point_face(
    std::vector<Point<2>>                              &i_unit,
    std::vector<Point<2>>                              &j_unit,
    std::vector<Point<2>>                              &i_cell,
    std::vector<Point<2>>                              &j_cell,
    const typename DoFHandler<2>::active_cell_iterator &cell_i,
    const typename DoFHandler<2>::active_cell_iterator &cell_j,
    unsigned int                                        non_com_i,
    unsigned int                                        non_com_j)
  {
    std::vector<Point<2>> vertices;
    Point<2>              vi = cell_i->vertex(non_com_i);
    Point<2>              vj = cell_j->vertex(non_com_j);
    for (unsigned int d = 0; d < 3; ++d)
      {
        Point<2> diff = cell_i->vertex(non_com_i);
        diff -= cell_i->vertex(d);
        if (diff.norm() > 1e-12)
          vertices.emplace_back(cell_i->vertex(d));
      }

    Tensor<2, 2> Bi;
    Tensor<2, 2> Bj;

    Bi[0][0] = vertices[1][0] - vertices[0][0];
    Bi[1][0] = vi[0] - vertices[1][0];
    Bi[0][1] = vertices[1][1] - vertices[0][1];
    Bi[1][1] = vi[1] - vertices[1][1];

    Bj[0][0] = vertices[1][0] - vertices[0][0];
    Bj[1][0] = vj[0] - vertices[1][0];
    Bj[0][1] = vertices[1][1] - vertices[0][1];
    Bj[1][1] = vj[1] - vertices[1][1];

    for (unsigned int i = 0; i < i_unit.size(); ++i)
      {
        i_cell[i] = i_unit[i] * Bi + vertices[1];
        j_cell[i] = j_unit[i] * Bj + vertices[1];
      }
    return std::make_tuple(Bi, Bj, vertices[1]);
  }
  void
  copy_from_local_to_global(
    const FullMatrix<double>                   &local_matrix,
    const std::vector<types::global_dof_index> &indices,
    const std::vector<types::global_dof_index> &active_indices,
    FullMatrix<double>                         &matrix)
  {
    for (unsigned int i = 0; i < indices.size(); ++i)
      if (active_indices[i] != numbers::invalid_unsigned_int)
        for (unsigned int j = 0; j < indices.size(); ++j)
          if (active_indices[j] != numbers::invalid_unsigned_int)
            {
              matrix.add(active_indices[i],
                         active_indices[j],
                         local_matrix(i, j));
              matrix.add(active_indices[j],
                         active_indices[i],
                         local_matrix(i, j));
            }
  }
} // namespace


template <int dim>
IntegralFractionalLaplacian<dim>::IntegralFractionalLaplacian(
  const std::shared_ptr<TestParameters<dim>> prm)
  : prm(prm)
  , fe_degree(1)
  , fe(fe_degree)
  , quadrature_formula(2)
  , dof_handler(triangulation)
  , mapping(FE_SimplexP<dim>(1))
{}

template <int dim>
void
IntegralFractionalLaplacian<dim>::make_grid()
{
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
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::make_volume_constrained_grid()
{
  GridIn<dim> grid_in;
  grid_in.attach_triangulation(triangulation);
  std::ifstream input_file("circleb2.vtk");
  grid_in.read_vtk(input_file);

  for (auto &cell : triangulation.active_cell_iterators())
    if (cell->center().norm() > 1.0)
      cell->recursively_set_material_id(1);
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::setup_system()
{
  dof_handler.distribute_dofs(fe);
  std::cout << "Number of cells: " << triangulation.n_cells() << std::endl;
  std::cout << "Number of degrees of freedom: " << dof_handler.n_dofs()
            << std::endl;

  std::vector<types::global_dof_index> indices(3);
  std::vector<Point<dim>>              points(dof_handler.n_dofs());


  n_active_dofs = 0;
  active_dof_index.resize(dof_handler.n_dofs());
  std::fill(active_dof_index.begin(), active_dof_index.end(), 0);
  std::vector<types::global_dof_index> local_indices(fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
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
                    active_dof_index[face_local_indices[i]] =
                      numbers::invalid_unsigned_int;
                }
            }
        }
    }
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        active_dof_index[i] = n_active_dofs;
        n_active_dofs++;
      }

  std::cout << "Number of active degrees of freedom: " << n_active_dofs
            << std::endl;

  system_matrix.reinit(n_active_dofs, n_active_dofs);

  solution.reinit(n_active_dofs);
  system_rhs.reinit(n_active_dofs);
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::assemble_system_one_cell(
  const typename dealii::DoFHandler<dim>::active_cell_iterator &cell_j,
  CellAssemblingScratchData                                    &scratch,
  PerTaskData                                                  &task)
{
  task.local_matrix = 0;

  if (scratch.cell_i->global_active_cell_index() >
      cell_j->global_active_cell_index())
    return;

  if (scratch.cell_i->material_id() == 1 && cell_j->material_id() == 1)
    return;

  const unsigned int dofs_per_cell_i = scratch.fev_i.get_fe().dofs_per_cell;
  const unsigned int dofs_per_cell_j = scratch.fev_j.get_fe().dofs_per_cell;
  std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell_i);
  std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell_j);
  const auto                          &cell_i = scratch.cell_i;



  cell_i->get_dof_indices(local_dofs_i);
  cell_j->get_dof_indices(local_dofs_j);
  std::vector<std::tuple<types::global_dof_index, unsigned int, unsigned int>>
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
      disjoint_cells_assembler(cell_i, cell_j, scratch, task);
    }
  else if (shared_vertices.size() == 1)
    {
      VertexAssemblingScratchData scratch(std::get<0>(shared_vertices[0]),
                                          std::get<1>(shared_vertices[0]),
                                          std::get<2>(shared_vertices[0]));
      vertex_shared_cells_assembler(cell_i, cell_j, scratch, task);
    }
  else if (shared_vertices.size() == 2)
    {
      auto com_global_index = std::make_pair(std::get<0>(shared_vertices[0]),
                                             std::get<0>(shared_vertices[1]));
      unsigned int non_com_local_index_i =
        3 - std::get<1>(shared_vertices[0]) - std::get<1>(shared_vertices[1]);
      unsigned int non_com_local_index_j =
        3 - std::get<2>(shared_vertices[0]) - std::get<2>(shared_vertices[1]);

      FaceAssemblingScratchData scratch(com_global_index,
                                        non_com_local_index_i,
                                        non_com_local_index_j);
      edge_shared_cells_assembler(cell_i, cell_j, scratch, task);
    }
  else if (shared_vertices.size() == 3)
    {
    }
  else
    {
      Assert(false,
             ExcMessage("Vertex-sharing check reaches an impossible case."));
    }
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::copy_local_to_global(const PerTaskData &task)
{
  copy_from_local_to_global(task.local_matrix,
                            task.dof_indices,
                            task.active_dof_indices,
                            system_matrix);
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::compute_rhs()
{
  system_rhs = 0;

  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  FEValues<dim>      fe_values(mapping, fe, quadrature_formula, update_flags);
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
                 prm->rhs.value(fe_values.quadrature_point(q_index)) *
                 fe_values.JxW(q_index));
          }
        cell->get_dof_indices(local_dof_indices);
        for (const unsigned int i : fe_values.dof_indices())
          if (active_dof_index[local_dof_indices[i]] !=
              numbers::invalid_unsigned_int)
            system_rhs(active_dof_index[local_dof_indices[i]]) += cell_rhs(i);
      }
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::assemble_one_cell(
  const typename DoFHandler<dim>::active_cell_iterator &cell_i,
  CellAssemblingScratchData &,
  PerTaskData &)
{
  // if (cell_i->material_id() == 1)
  //   return;
  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  CellAssemblingScratchData scratch(
    mapping, fe, quadrature_formula, update_flags, cell_i);
  PerTaskData task(6);

  WorkStream::run(dof_handler.begin_active(),
                  dof_handler.end(),
                  *this,
                  &IntegralFractionalLaplacian<dim>::assemble_system_one_cell,
                  &IntegralFractionalLaplacian<dim>::copy_local_to_global,
                  scratch,
                  task);
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::assemble_system()
{
  system_matrix = 0;
  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  CellAssemblingScratchData scratch(
    mapping, fe, quadrature_formula, update_flags, dof_handler.begin_active());
  PerTaskData task(6);


  WorkStream::run(dof_handler.begin_active(),
                  dof_handler.end(),
                  *this,
                  &IntegralFractionalLaplacian<dim>::assemble_one_cell,
                  &IntegralFractionalLaplacian<dim>::dummy_copier,
                  scratch,
                  task);

  WorkStream::run(
    dof_handler.begin_active(),
    dof_handler.end(),
    *this,
    &IntegralFractionalLaplacian<dim>::cell_shared_cells_assembler,
    &IntegralFractionalLaplacian<dim>::copy_local_to_global,
    scratch,
    task);
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::assemble_complement()
{
  UpdateFlags update_flags =
    update_values | update_quadrature_points | update_JxW_values;
  PerTaskData                     task(3);
  ComplementAssemblingScratchData scratch(mapping,
                                          fe,
                                          quadrature_formula,
                                          update_flags);
  WorkStream::run(dof_handler.begin_active(),
                  dof_handler.end(),
                  *this,
                  &IntegralFractionalLaplacian<dim>::complement_cells_assembler,
                  &IntegralFractionalLaplacian<dim>::copy_local_to_global,
                  scratch,
                  task);
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::solve()
{
  std::cout << "Matrix norm: " << system_matrix.frobenius_norm() << std::endl;
  std::cout << "RHS norm   : " << system_rhs.l2_norm() << std::endl;
  SolverControl solver_control(2000, 1e-12);
  auto          print_condition_number = [&](double condition_number) {
    std::cout << "  Estimated conditioner number : " << condition_number
              << std::endl;
  };
  SolverCG<Vector<double>> solver(solver_control);
  solver.connect_condition_number_slot(print_condition_number);
  solver.solve(system_matrix, solution, system_rhs, PreconditionIdentity());
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::output_results() const
{
  DataOut<dim>   data_out;
  Vector<double> extend_solution(dof_handler.n_dofs());
  extend_solution    = 0;
  unsigned int count = 0;
  for (unsigned int i = 0; i < dof_handler.n_dofs(); ++i)
    if (active_dof_index[i] != numbers::invalid_unsigned_int)
      {
        extend_solution[i] = solution[count];
        count++;
      }

  data_out.attach_dof_handler(dof_handler);
  data_out.add_data_vector(extend_solution, "solution");
  data_out.build_patches(mapping);
  std::ofstream output("solution.vtk");
  data_out.write_vtk(output);
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::run()
{
  make_grid();
  setup_system();
  assemble_system();
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::apply_zero_boundary_values()
{
  std::map<types::global_dof_index, double> boundary_values;
  VectorTools::interpolate_boundary_values(dof_handler,
                                           0,
                                           Functions::ZeroFunction<dim>(),
                                           boundary_values);
  for (const auto &bc : boundary_values)
    {
      for (unsigned int k = 0; k < dof_handler.n_dofs(); ++k)
        {
          system_matrix(bc.first, k) = 0;
          system_matrix(k, bc.first) = 0;
        }
      system_matrix(bc.first, bc.first) = 1;
      system_rhs(bc.first)              = bc.second;
    }
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::apply_nonlocal_zero_boundary_values(
  const dealii::types::material_id id)
{
  std::map<types::global_dof_index, double> nonlocal_boundary_values;
  std::vector<types::global_dof_index>      dof_indices(fe.dofs_per_cell);
  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->material_id() == id)
      {
        cell->get_dof_indices(dof_indices);
        for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
          nonlocal_boundary_values.insert(std::make_pair(dof_indices[i], 0));
      }
  std::cout << "Matrix norm: " << system_rhs.l2_norm() << std::endl;

  for (const auto &bc : nonlocal_boundary_values)
    {
      for (unsigned int k = 0; k < dof_handler.n_dofs(); ++k)
        {
          system_matrix(bc.first, k) = 0;
          system_matrix(k, bc.first) = 0;
        }
      system_matrix(bc.first, bc.first) = 1;
      system_rhs(bc.first)              = bc.second;
    }
  std::cout << "Matrix norm: " << system_rhs.l2_norm() << std::endl;
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::disjoint_cells_assembler(
  const typename DoFHandler<dim>::active_cell_iterator &cell_i,
  const typename DoFHandler<dim>::active_cell_iterator &cell_j,
  CellAssemblingScratchData                            &scratch,
  PerTaskData                                          &task)
{
  const unsigned int n_quad_i      = scratch.fev_i.get_quadrature().size();
  const unsigned int n_quad_j      = scratch.fev_j.get_quadrature().size();
  const unsigned int dofs_per_cell = scratch.fev_i.get_fe().dofs_per_cell;

  task.local_matrix = 0;
  task.dof_indices.resize(6);
  task.active_dof_indices.resize(6);

  scratch.fev_i.reinit(cell_i);
  scratch.fev_j.reinit(cell_j);

  std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell);
  std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell);

  cell_i->get_dof_indices(local_dofs_i);
  cell_j->get_dof_indices(local_dofs_j);
  for (unsigned int i = 0; i < dofs_per_cell; ++i)
    {
      task.dof_indices[i]                 = local_dofs_i[i];
      task.dof_indices[i + dofs_per_cell] = local_dofs_j[i];
    }
  for (unsigned int i = 0; i < 6; ++i)
    task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

  for (unsigned int qi = 0; qi < n_quad_i; ++qi)
    {
      const auto   quad_i = scratch.fev_i.quadrature_point(qi);
      const auto   JxW_i  = scratch.fev_i.JxW(qi);
      const double coe    = prm->coefficient.value(quad_i);
      const double s_i    = prm->fractional_power.value(quad_i);

      for (unsigned int qj = 0; qj < n_quad_j; ++qj)
        {
          const auto   quad_j = scratch.fev_j.quadrature_point(qj);
          const auto   JxW_j  = scratch.fev_j.JxW(qj);
          const double s_j    = prm->fractional_power.value(quad_j);

          // double check here for evaluation of the quad point i or j
          // for the fractional power function
          const double kernel =
            coe / pow(quad_j.distance(quad_i), (dim + s_i + s_j) / 2.0);

          for (unsigned int k = 0; k < dofs_per_cell * 2; ++k)
            {
              const double phi_k_x =
                (k < dofs_per_cell) ? scratch.fev_i.shape_value(k, qi) : 0;
              const double phi_k_y =
                (k < dofs_per_cell) ?
                  0 :
                  scratch.fev_j.shape_value(k - dofs_per_cell, qj);
              for (unsigned int l = 0; l < dofs_per_cell * 2; ++l)
                {
                  const double phi_l_x =
                    (l < dofs_per_cell) ? scratch.fev_i.shape_value(l, qi) : 0;
                  const double phi_l_y =
                    (l < dofs_per_cell) ?
                      0 :
                      scratch.fev_j.shape_value(l - dofs_per_cell, qj);

                  task.local_matrix(k, l) +=
                    ((phi_k_x - phi_k_y) * (phi_l_x - phi_l_y)) * kernel *
                    (JxW_i * JxW_j);
                }
            }
        }
    }
}

// MISSING THE COEFFICIENT DEPENDING ON X

template <int dim>
void
IntegralFractionalLaplacian<dim>::vertex_shared_cells_assembler(
  const typename DoFHandler<dim>::active_cell_iterator &cell_i,
  const typename DoFHandler<dim>::active_cell_iterator &cell_j,
  VertexAssemblingScratchData                          &scratch,
  PerTaskData                                          &task)
{
  const unsigned int dofs_per_cell = dim + 1;
  const double       area_i        = cell_i->measure();
  const double       area_j        = cell_j->measure();
  const double       det           = 4 * area_i * area_j;
  // const double       powers = (prm->fractional_power.value(cell_i->center())
  // +
  //                        prm->fractional_power.value(cell_j->center())) /
  //                       2.;

  task.local_matrix = 0;
  task.dof_indices.resize(5);
  task.active_dof_indices.resize(5);

  std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell);
  std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell);

  cell_i->get_dof_indices(local_dofs_i);
  cell_j->get_dof_indices(local_dofs_j);

  AssertDimension(task.dof_indices.size(), 5);

  std::vector<unsigned int> ind_i;
  std::vector<unsigned int> ind_j;
  for (unsigned int d = 0; d < 3; ++d)
    {
      if (scratch.com_local_index_i != d)
        ind_i.emplace_back(d);
      if (scratch.com_local_index_j != d)
        ind_j.emplace_back(d);
    }
  task.dof_indices[0] = scratch.com_global_index;
  task.dof_indices[1] = local_dofs_i[ind_i[0]];
  task.dof_indices[2] = local_dofs_i[ind_i[1]];
  task.dof_indices[3] = local_dofs_j[ind_j[0]];
  task.dof_indices[4] = local_dofs_j[ind_j[1]];

  for (unsigned int i = 0; i < 5; ++i)
    task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

  QGauss<3> quad_eta(7);
  QGauss<1> quad_xi(3);

  std::vector<Point<2>> i_unit_q_1(quad_eta.size());
  std::vector<Point<2>> j_unit_q_1(quad_eta.size());
  std::vector<Point<2>> i_unit_q_2(quad_eta.size());
  std::vector<Point<2>> j_unit_q_2(quad_eta.size());

  std::vector<Point<2>> i_cell_q_1(quad_eta.size());
  std::vector<Point<2>> j_cell_q_1(quad_eta.size());
  std::vector<Point<2>> i_cell_q_2(quad_eta.size());
  std::vector<Point<2>> j_cell_q_2(quad_eta.size());

  BE_Vertex1 be1;
  BE_Vertex2 be2;

  const auto xi_q  = quad_xi.get_points();
  const auto eta_q = quad_eta.get_points();

  for (unsigned int q = 0; q < quad_eta.size(); ++q)
    {
      const auto unit_1_pair = be1.get_pair(eta_q[q]);
      const auto unit_2_pair = be2.get_pair(eta_q[q]);

      i_unit_q_1[q] = unit_1_pair.first;
      j_unit_q_1[q] = unit_1_pair.second;
      i_unit_q_2[q] = unit_2_pair.first;
      j_unit_q_2[q] = unit_2_pair.second;
    }

  auto B = compute_be_quad_point_vertex(i_unit_q_1,
                                        j_unit_q_1,
                                        i_cell_q_1,
                                        j_cell_q_1,
                                        cell_i,
                                        cell_j,
                                        scratch.com_local_index_i,
                                        scratch.com_local_index_j);
  compute_be_quad_point_vertex(i_unit_q_2,
                               j_unit_q_2,
                               i_cell_q_2,
                               j_cell_q_2,
                               cell_i,
                               cell_j,
                               scratch.com_local_index_i,
                               scratch.com_local_index_j);
  auto Bi = B.first;
  auto Bj = B.second;

  for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
    for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
      {
        const Point<dim> x_q_1(xi_q[qxi][0] * (i_unit_q_1[qeta] * Bi) +
                               cell_i->vertex(scratch.com_local_index_i));
        const Point<dim> y_q_1(xi_q[qxi][0] * (j_unit_q_1[qeta] * Bj) +
                               cell_j->vertex(scratch.com_local_index_j));
        const double     power_q_1 = (prm->fractional_power.value(x_q_1) +
                                  prm->fractional_power.value(y_q_1)) /
                                 2.;
        const double coe1 = prm->coefficient.value(x_q_1);

        const double kernel1 = pow(xi_q[qxi][0], 3. - 2. * power_q_1) *
                               eta_q[qeta][1] /
                               pow(i_cell_q_1[qeta].distance(j_cell_q_1[qeta]),
                                   dim / 2.0 + power_q_1) *
                               coe1;

        std::vector<double> psi_q_k_1(be1.n());
        std::vector<double> psi_q_l_1(be1.n());
        be1.evaluate(eta_q[qeta], psi_q_k_1);
        be1.evaluate(eta_q[qeta], psi_q_l_1);

        for (unsigned int k = 0; k < be1.n(); ++k)
          for (unsigned int l = 0; l < be1.n(); ++l)
            task.local_matrix(k, l) += kernel1 * psi_q_k_1[k] * psi_q_l_1[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;

        //----------------------------------------------------------------
        const Point<dim> x_q_2(xi_q[qxi][0] * (i_unit_q_2[qeta] * Bi) +
                               cell_i->vertex(scratch.com_local_index_i));
        const Point<dim> y_q_2(xi_q[qxi][0] * (j_unit_q_2[qeta] * Bj) +
                               cell_j->vertex(scratch.com_local_index_j));
        const double     power_q_2 = (prm->fractional_power.value(x_q_2) +
                                  prm->fractional_power.value(y_q_2)) /
                                 2.;
        const double coe2 = prm->coefficient.value(x_q_2);

        const double kernel2 = pow(xi_q[qxi][0], 3. - 2. * power_q_2) *
                               eta_q[qeta][1] /
                               pow(i_cell_q_2[qeta].distance(j_cell_q_2[qeta]),
                                   dim / 2.0 + power_q_2) *
                               coe2;

        std::vector<double> psi_q_k_2(be2.n());
        std::vector<double> psi_q_l_2(be2.n());
        be2.evaluate(eta_q[qeta], psi_q_k_2);
        be2.evaluate(eta_q[qeta], psi_q_l_2);

        for (unsigned int k = 0; k < be2.n(); ++k)
          for (unsigned int l = 0; l < be2.n(); ++l)
            task.local_matrix(k, l) += kernel2 * psi_q_k_2[k] * psi_q_l_2[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
      }
}

template <int dim>
void
IntegralFractionalLaplacian<dim>::edge_shared_cells_assembler(
  const typename DoFHandler<dim>::active_cell_iterator &cell_i,
  const typename DoFHandler<dim>::active_cell_iterator &cell_j,
  FaceAssemblingScratchData                            &scratch,
  PerTaskData                                          &task)
{
  const unsigned int dofs_per_cell = dim + 1;
  const double       area_i        = cell_i->measure();
  const double       area_j        = cell_j->measure();
  const double       det           = 4 * area_i * area_j;
  // const double       powers = (prm->fractional_power.value(cell_i->center())
  // +
  //                        prm->fractional_power.value(cell_j->center())) /
  //                       2.;

  task.local_matrix = 0;
  task.dof_indices.resize(4);
  task.active_dof_indices.resize(4);

  std::vector<types::global_dof_index> local_dofs_i(dofs_per_cell);
  std::vector<types::global_dof_index> local_dofs_j(dofs_per_cell);

  cell_i->get_dof_indices(local_dofs_i);
  cell_j->get_dof_indices(local_dofs_j);

  AssertDimension(task.dof_indices.size(), 4);

  task.dof_indices[0] = scratch.com_global_index.first;
  task.dof_indices[1] = scratch.com_global_index.second;
  task.dof_indices[2] = local_dofs_i[scratch.non_com_local_index_i];
  task.dof_indices[3] = local_dofs_j[scratch.non_com_local_index_j];
  for (unsigned int i = 0; i < 4; ++i)
    task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

  QGauss<3> quad_eta(7);
  QGauss<1> quad_xi(3);

  std::vector<Point<2>> i_unit_q_1(quad_eta.size());
  std::vector<Point<2>> j_unit_q_1(quad_eta.size());
  std::vector<Point<2>> i_unit_q_2(quad_eta.size());
  std::vector<Point<2>> j_unit_q_2(quad_eta.size());
  std::vector<Point<2>> i_unit_q_3(quad_eta.size());
  std::vector<Point<2>> j_unit_q_3(quad_eta.size());
  std::vector<Point<2>> i_unit_q_4(quad_eta.size());
  std::vector<Point<2>> j_unit_q_4(quad_eta.size());
  std::vector<Point<2>> i_unit_q_5(quad_eta.size());
  std::vector<Point<2>> j_unit_q_5(quad_eta.size());

  std::vector<Point<2>> i_cell_q_1(quad_eta.size());
  std::vector<Point<2>> j_cell_q_1(quad_eta.size());
  std::vector<Point<2>> i_cell_q_2(quad_eta.size());
  std::vector<Point<2>> j_cell_q_2(quad_eta.size());
  std::vector<Point<2>> i_cell_q_3(quad_eta.size());
  std::vector<Point<2>> j_cell_q_3(quad_eta.size());
  std::vector<Point<2>> i_cell_q_4(quad_eta.size());
  std::vector<Point<2>> j_cell_q_4(quad_eta.size());
  std::vector<Point<2>> i_cell_q_5(quad_eta.size());
  std::vector<Point<2>> j_cell_q_5(quad_eta.size());

  BE_Edge1 be1;
  BE_Edge2 be2;
  BE_Edge3 be3;
  BE_Edge4 be4;
  BE_Edge5 be5;

  const auto xi_q  = quad_xi.get_points();
  const auto eta_q = quad_eta.get_points();

  for (unsigned int q = 0; q < quad_eta.size(); ++q)
    {
      const auto unit_1_pair = be1.get_pair(eta_q[q]);
      const auto unit_2_pair = be2.get_pair(eta_q[q]);
      const auto unit_3_pair = be3.get_pair(eta_q[q]);
      const auto unit_4_pair = be4.get_pair(eta_q[q]);
      const auto unit_5_pair = be5.get_pair(eta_q[q]);

      i_unit_q_1[q] = unit_1_pair.first;
      j_unit_q_1[q] = unit_1_pair.second;
      i_unit_q_2[q] = unit_2_pair.first;
      j_unit_q_2[q] = unit_2_pair.second;
      i_unit_q_3[q] = unit_3_pair.first;
      j_unit_q_3[q] = unit_3_pair.second;
      i_unit_q_4[q] = unit_4_pair.first;
      j_unit_q_4[q] = unit_4_pair.second;
      i_unit_q_5[q] = unit_5_pair.first;
      j_unit_q_5[q] = unit_5_pair.second;
    }

  auto B = compute_be_quad_point_face(i_unit_q_1,
                                      j_unit_q_1,
                                      i_cell_q_1,
                                      j_cell_q_1,
                                      cell_i,
                                      cell_j,
                                      scratch.non_com_local_index_i,
                                      scratch.non_com_local_index_j);
  compute_be_quad_point_face(i_unit_q_2,
                             j_unit_q_2,
                             i_cell_q_2,
                             j_cell_q_2,
                             cell_i,
                             cell_j,
                             scratch.non_com_local_index_i,
                             scratch.non_com_local_index_j);
  compute_be_quad_point_face(i_unit_q_3,
                             j_unit_q_3,
                             i_cell_q_3,
                             j_cell_q_3,
                             cell_i,
                             cell_j,
                             scratch.non_com_local_index_i,
                             scratch.non_com_local_index_j);
  compute_be_quad_point_face(i_unit_q_4,
                             j_unit_q_4,
                             i_cell_q_4,
                             j_cell_q_4,
                             cell_i,
                             cell_j,
                             scratch.non_com_local_index_i,
                             scratch.non_com_local_index_j);
  compute_be_quad_point_face(i_unit_q_5,
                             j_unit_q_5,
                             i_cell_q_5,
                             j_cell_q_5,
                             cell_i,
                             cell_j,
                             scratch.non_com_local_index_i,
                             scratch.non_com_local_index_j);
  auto Bi = std::get<0>(B);
  auto Bj = std::get<1>(B);
  auto v  = std::get<2>(B);

  // todo: optimize by switch the loop order
  for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
    for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
      {
        const Point<dim> x_q_1(xi_q[qxi][0] * (i_unit_q_1[qeta] * Bi) + v);
        const Point<dim> y_q_1(xi_q[qxi][0] * (j_unit_q_1[qeta] * Bj) + v);
        const double     power_q_1 = (prm->fractional_power.value(x_q_1) +
                                  prm->fractional_power.value(y_q_1)) /
                                 2.;
        const double coe1 = prm->coefficient.value(x_q_1);

        std::vector<double> psi_q_1(be1.n());
        const double        jacobian_q_1 = be1.evaluate(eta_q[qeta], psi_q_1);

        const double kernel1 = pow(xi_q[qxi][0], 3. - 2. * power_q_1) *
                               jacobian_q_1 /
                               pow(i_cell_q_1[qeta].distance(j_cell_q_1[qeta]),
                                   dim / 2.0 + power_q_1) *
                               coe1;

        for (unsigned int k = 0; k < be1.n(); ++k)
          for (unsigned int l = 0; l < be1.n(); ++l)
            task.local_matrix(k, l) += kernel1 * psi_q_1[k] * psi_q_1[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
        //----------------------------------------------------------------
        const Point<dim> x_q_2(xi_q[qxi][0] * (i_unit_q_2[qeta] * Bi) + v);
        const Point<dim> y_q_2(xi_q[qxi][0] * (j_unit_q_2[qeta] * Bj) + v);
        const double     power_q_2 = (prm->fractional_power.value(x_q_2) +
                                  prm->fractional_power.value(y_q_2)) /
                                 2.;
        const double coe2 = prm->coefficient.value(x_q_2);

        std::vector<double> psi_q_2(be2.n());
        const double        jacobian_q_2 = be2.evaluate(eta_q[qeta], psi_q_2);

        const double kernel2 = pow(xi_q[qxi][0], 3. - 2. * power_q_2) *
                               jacobian_q_2 /
                               pow(i_cell_q_2[qeta].distance(j_cell_q_2[qeta]),
                                   dim / 2.0 + power_q_2) *
                               coe2;

        for (unsigned int k = 0; k < be2.n(); ++k)
          for (unsigned int l = 0; l < be2.n(); ++l)
            task.local_matrix(k, l) += kernel2 * psi_q_2[k] * psi_q_2[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
        //----------------------------------------------------------------
        const Point<dim> x_q_3(xi_q[qxi][0] * (i_unit_q_3[qeta] * Bi) + v);
        const Point<dim> y_q_3(xi_q[qxi][0] * (j_unit_q_3[qeta] * Bj) + v);
        const double     power_q_3 = (prm->fractional_power.value(x_q_3) +
                                  prm->fractional_power.value(y_q_3)) /
                                 2.;
        const double coe3 = prm->coefficient.value(x_q_3);

        std::vector<double> psi_q_3(be3.n());
        const double        jacobian_q_3 = be3.evaluate(eta_q[qeta], psi_q_3);

        const double kernel3 = pow(xi_q[qxi][0], 3. - 2. * power_q_3) *
                               jacobian_q_3 /
                               pow(i_cell_q_3[qeta].distance(j_cell_q_3[qeta]),
                                   dim / 2.0 + power_q_3) *
                               coe3;

        for (unsigned int k = 0; k < be3.n(); ++k)
          for (unsigned int l = 0; l < be3.n(); ++l)
            task.local_matrix(k, l) += kernel3 * psi_q_3[k] * psi_q_3[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
        //----------------------------------------------------------------
        const Point<dim> x_q_4(xi_q[qxi][0] * (i_unit_q_4[qeta] * Bi) + v);
        const Point<dim> y_q_4(xi_q[qxi][0] * (j_unit_q_4[qeta] * Bj) + v);
        const double     power_q_4 = (prm->fractional_power.value(x_q_4) +
                                  prm->fractional_power.value(y_q_4)) /
                                 2.;
        const double coe4 = prm->coefficient.value(x_q_4);

        std::vector<double> psi_q_4(be4.n());
        const double        jacobian_q_4 = be4.evaluate(eta_q[qeta], psi_q_4);

        const double kernel4 = pow(xi_q[qxi][0], 3. - 2. * power_q_4) *
                               jacobian_q_4 /
                               pow(i_cell_q_4[qeta].distance(j_cell_q_4[qeta]),
                                   dim / 2.0 + power_q_4) *
                               coe4;

        for (unsigned int k = 0; k < be4.n(); ++k)
          for (unsigned int l = 0; l < be4.n(); ++l)
            task.local_matrix(k, l) += kernel4 * psi_q_4[k] * psi_q_4[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
        //----------------------------------------------------------------
        const Point<dim> x_q_5(xi_q[qxi][0] * (i_unit_q_5[qeta] * Bi) + v);
        const Point<dim> y_q_5(xi_q[qxi][0] * (j_unit_q_5[qeta] * Bj) + v);
        const double     power_q_5 = (prm->fractional_power.value(x_q_5) +
                                  prm->fractional_power.value(y_q_5)) /
                                 2.;
        const double coe5 = prm->coefficient.value(x_q_5);

        std::vector<double> psi_q_5(be5.n());
        const double        jacobian_q_5 = be5.evaluate(eta_q[qeta], psi_q_5);

        const double kernel5 = pow(xi_q[qxi][0], 3. - 2. * power_q_5) *
                               jacobian_q_5 /
                               pow(i_cell_q_5[qeta].distance(j_cell_q_5[qeta]),
                                   dim / 2.0 + power_q_5) *
                               coe5;

        for (unsigned int k = 0; k < be5.n(); ++k)
          for (unsigned int l = 0; l < be5.n(); ++l)
            task.local_matrix(k, l) += kernel5 * psi_q_5[k] * psi_q_5[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
      }
}


template <int dim>
void
IntegralFractionalLaplacian<dim>::cell_shared_cells_assembler(
  const typename DoFHandler<dim>::active_cell_iterator &cell,
  CellAssemblingScratchData &,
  PerTaskData &task)
{
  task.local_matrix = 0;
  task.dof_indices.resize(3);
  task.active_dof_indices.resize(3);

  if (cell->material_id() == 1)
    return;

  const double powers = prm->fractional_power.value(cell->center());

  const unsigned int dofs_per_cell = dim + 1;
  const double       area          = cell->measure();
  const double       det           = 4 * area * area;

  std::vector<types::global_dof_index> local_dofs(dofs_per_cell);

  AssertDimension(task.dof_indices.size(), 3);
  cell->get_dof_indices(task.dof_indices);
  for (unsigned int i = 0; i < 3; ++i)
    task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

  QGauss<3> quad_eta(9);
  QGauss<1> quad_xi(3);

  std::vector<Point<2>> unit_q_1(quad_eta.size());
  std::vector<Point<2>> unit_q_2(quad_eta.size());
  std::vector<Point<2>> unit_q_3(quad_eta.size());

  std::vector<Point<2>> unit_q_1_x(quad_eta.size());
  std::vector<Point<2>> unit_q_2_x(quad_eta.size());
  std::vector<Point<2>> unit_q_3_x(quad_eta.size());

  std::vector<Point<2>> unit_q_1_y(quad_eta.size());
  std::vector<Point<2>> unit_q_2_y(quad_eta.size());
  std::vector<Point<2>> unit_q_3_y(quad_eta.size());

  // std::vector<Point<2>> unit_q_zero_1_x(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_2_x(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_3_x(quad_eta.size());

  // std::vector<Point<2>> unit_q_zero_d_1_x(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_d_2_x(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_d_3_x(quad_eta.size());

  // std::vector<Point<2>> unit_q_zero_1_y(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_2_y(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_3_y(quad_eta.size());

  // std::vector<Point<2>> unit_q_zero_d_1_y(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_d_2_y(quad_eta.size());
  // std::vector<Point<2>> unit_q_zero_d_3_y(quad_eta.size());

  std::vector<Point<2>> cell_q_1_x(quad_eta.size());
  std::vector<Point<2>> cell_q_2_x(quad_eta.size());
  std::vector<Point<2>> cell_q_3_x(quad_eta.size());

  std::vector<Point<2>> cell_q_1_y(quad_eta.size());
  std::vector<Point<2>> cell_q_2_y(quad_eta.size());
  std::vector<Point<2>> cell_q_3_y(quad_eta.size());

  BE_Cell1 be1;
  BE_Cell2 be2;
  BE_Cell3 be3;

  const auto xi_q  = quad_xi.get_points();
  const auto eta_q = quad_eta.get_points();

  for (unsigned int q = 0; q < quad_eta.size(); ++q)
    {
      unit_q_1[q] = be1.get_point(eta_q[q]);
      unit_q_2[q] = be2.get_point(eta_q[q]);
      unit_q_3[q] = be3.get_point(eta_q[q]);

      const auto unit_1_pair_x = be1.get_pair_x(eta_q[q]);
      const auto unit_2_pair_x = be2.get_pair_x(eta_q[q]);
      const auto unit_3_pair_x = be3.get_pair_x(eta_q[q]);

      unit_q_1_x[q] = unit_1_pair_x.first;
      unit_q_2_x[q] = unit_2_pair_x.first;
      unit_q_3_x[q] = unit_3_pair_x.first;

      const auto unit_1_pair_y = be1.get_pair_y(eta_q[q]);
      const auto unit_2_pair_y = be2.get_pair_y(eta_q[q]);
      const auto unit_3_pair_y = be3.get_pair_y(eta_q[q]);

      unit_q_1_y[q] = unit_1_pair_y.first;
      unit_q_2_y[q] = unit_2_pair_y.first;
      unit_q_3_y[q] = unit_3_pair_y.first;

      // Point<3>   eta_zero_q(eta_q[q][0], 0, eta_q[q][2]);
      // const auto unit_1_pair_zero_x = be1.get_pair_x(eta_zero_q);
      // const auto unit_2_pair_zero_x = be2.get_pair_x(eta_zero_q);
      // const auto unit_3_pair_zero_x = be3.get_pair_x(eta_zero_q);

      // unit_q_zero_1_x[q]   = unit_1_pair_zero_x.first;
      // unit_q_zero_d_1_x[q] = unit_1_pair_zero_x.second;
      // unit_q_zero_2_x[q]   = unit_2_pair_zero_x.first;
      // unit_q_zero_d_2_x[q] = unit_2_pair_zero_x.second;
      // unit_q_zero_3_x[q]   = unit_3_pair_zero_x.first;
      // unit_q_zero_d_3_x[q] = unit_3_pair_zero_x.second;

      // const auto unit_1_pair_zero_y = be1.get_pair_y(eta_zero_q);
      // const auto unit_2_pair_zero_y = be2.get_pair_y(eta_zero_q);
      // const auto unit_3_pair_zero_y = be3.get_pair_y(eta_zero_q);

      // unit_q_zero_1_y[q]   = unit_1_pair_zero_y.first;
      // unit_q_zero_d_1_y[q] = unit_1_pair_zero_y.second;
      // unit_q_zero_2_y[q]   = unit_2_pair_zero_y.first;
      // unit_q_zero_d_2_y[q] = unit_2_pair_zero_y.second;
      // unit_q_zero_3_y[q]   = unit_3_pair_zero_y.first;
      // unit_q_zero_d_3_y[q] = unit_3_pair_zero_y.second;
    }

  auto B = compute_be_quad_point(unit_q_1_x, cell_q_1_x, cell, 0);
  compute_be_quad_point(unit_q_2_x, cell_q_2_x, cell, 0);
  compute_be_quad_point(unit_q_3_x, cell_q_3_x, cell, 0);

  compute_be_quad_point(unit_q_1_y, cell_q_1_y, cell, 0);
  compute_be_quad_point(unit_q_2_y, cell_q_2_y, cell, 0);
  compute_be_quad_point(unit_q_3_y, cell_q_3_y, cell, 0);

  for (unsigned int qxi = 0; qxi < quad_xi.size(); ++qxi)
    for (unsigned int qeta = 0; qeta < quad_eta.size(); ++qeta)
      {
        const Point<dim> x_q_1(xi_q[qxi][0] * (unit_q_1_x[qeta] * B) +
                               cell->vertex(0));
        const Point<dim> y_q_1(xi_q[qxi][0] * (unit_q_1_y[qeta] * B) +
                               cell->vertex(0));
        const double     power_q_1 = (prm->fractional_power.value(x_q_1) +
                                  prm->fractional_power.value(y_q_1)) /
                                 2.;
        const double coe1 = prm->coefficient.value(x_q_1);

        // const Point<dim> x_q_zero_1(xi_q[qxi][0] * unit_q_zero_1_x[qeta] * B
        // +
        //                             cell->vertex(0));
        // const Point<dim> y_q_zero_1(xi_q[qxi][0] * unit_q_zero_1_y[qeta] * B
        // +
        //                             cell->vertex(0));
        // const double     power_q_zero_1 =
        //   (prm->fractional_power.value(x_q_zero_1) +
        //    prm->fractional_power.value(y_q_zero_1)) /
        //   2.;
        // const double power_q_d_1 =
        //   (get_power_gradient(x_q_zero_1) * (unit_q_zero_d_1_x[qeta] * B) +
        //    get_power_gradient(y_q_zero_1) * (unit_q_zero_d_1_y[qeta] * B)) /
        //   2.;

        std::vector<double> psi_q_1(be1.n());
        const double        jacobian_q_1 = be1.evaluate(eta_q[qeta], psi_q_1);

        // const double kernel1 =
        //   coe1 * pow(xi_q[qxi][0], 3. - 2. * power_q_1) *
        //   pow(eta_q[qeta][0], 2. - 2. * power_q_1) *
        //   (1. / (2. - 2. * power_q_zero_1) +
        //    2. * power_q_d_1 / pow(3. - 2. * power_q_zero_1, 2.)) /
        //   pow((unit_q_1[qeta] * B).norm(), 2. + 2. * power_q_1) *
        //   jacobian_q_1;

        const double kernel1 =
          (coe1 * jacobian_q_1 * pow(xi_q[qxi][0], 3. - 2. * power_q_1) *
           pow(eta_q[qeta][0], 2. - 2. * power_q_1)) /
          ((2 - 2. * powers) *
           pow((unit_q_1[qeta] * B).norm(), dim / 2.0 + power_q_1));

        for (unsigned int k = 0; k < be1.n(); ++k)
          for (unsigned int l = 0; l < be1.n(); ++l)
            task.local_matrix(k, l) += kernel1 * psi_q_1[k] * psi_q_1[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;

        // ----------------------------------------------------------------
        const Point<dim> x_q_2((xi_q[qxi][0] * unit_q_2_x[qeta]) * B +
                               cell->vertex(0));
        const Point<dim> y_q_2((xi_q[qxi][0] * unit_q_2_y[qeta]) * B +
                               cell->vertex(0));
        const double     power_q_2 = (prm->fractional_power.value(x_q_2) +
                                  prm->fractional_power.value(y_q_2)) /
                                 2.;
        const double coe2 = prm->coefficient.value(x_q_2);

        // const Point<dim> x_q_zero_2(xi_q[qxi][0] * unit_q_zero_2_x[qeta] * B
        // +
        //                             cell->vertex(0));
        // const Point<dim> y_q_zero_2(xi_q[qxi][0] * unit_q_zero_2_y[qeta] * B
        // +
        //                             cell->vertex(0));
        // const double     power_q_zero_2 =
        //   (prm->fractional_power.value(x_q_zero_2) +
        //    prm->fractional_power.value(y_q_zero_2)) /
        //   2.;
        // const double power_q_d_2 =
        //   (get_power_gradient(x_q_zero_2) * (unit_q_zero_d_2_x[qeta] * B) +
        //    get_power_gradient(y_q_zero_2) * (unit_q_zero_d_2_y[qeta] * B)) /
        //   2.;

        std::vector<double> psi_q_2(be2.n());
        const double        jacobian_q_2 = be2.evaluate(eta_q[qeta], psi_q_2);

        // const double kernel2 =
        //   coe2 * pow(xi_q[qxi][0], 3. - 2. * power_q_2) *
        //   pow(eta_q[qeta][0], 2. - 2. * power_q_2) *
        //   (1. / (2. - 2. * power_q_zero_2) +
        //    2. * power_q_d_2 / pow(3. - 2. * power_q_zero_2, 2.)) /
        //   pow((unit_q_2[qeta] * B).norm(), 2. + 2. * power_q_2) *
        //   jacobian_q_2;

        const double kernel2 =
          (coe2 * jacobian_q_2 * pow(xi_q[qxi][0], 3. - 2. * power_q_2) *
           pow(eta_q[qeta][0], 2. - 2. * power_q_2)) /
          ((2 - 2. * powers) *
           pow((unit_q_2[qeta] * B).norm(), dim / 2.0 + power_q_2));

        for (unsigned int k = 0; k < be2.n(); ++k)
          for (unsigned int l = 0; l < be2.n(); ++l)
            task.local_matrix(k, l) += kernel2 * psi_q_2[k] * psi_q_2[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
        //----------------------------------------------------------------
        const Point<dim> x_q_3((xi_q[qxi][0] * unit_q_3_x[qeta]) * B +
                               cell->vertex(0));
        const Point<dim> y_q_3((xi_q[qxi][0] * unit_q_3_y[qeta]) * B +
                               cell->vertex(0));
        const double     power_q_3 = (prm->fractional_power.value(x_q_3) +
                                  prm->fractional_power.value(y_q_3)) /
                                 2.;
        const double coe3 = prm->coefficient.value(x_q_3);

        // const Point<dim> x_q_zero_3(xi_q[qxi][0] * unit_q_zero_3_x[qeta] * B
        // +
        //                             cell->vertex(0));
        // const Point<dim> y_q_zero_3(xi_q[qxi][0] * unit_q_zero_3_y[qeta] * B
        // +
        //                             cell->vertex(0));
        // const double     power_q_zero_3 =
        //   (prm->fractional_power.value(x_q_zero_3) +
        //    prm->fractional_power.value(y_q_zero_3)) /
        //   2.;
        // const double power_q_d_3 =
        //   (get_power_gradient(x_q_zero_3) * (unit_q_zero_d_3_x[qeta] * B) +
        //    get_power_gradient(y_q_zero_3) * (unit_q_zero_d_3_y[qeta] * B)) /
        //   2.;

        std::vector<double> psi_q_3(be3.n());
        const double        jacobian_q_3 = be3.evaluate(eta_q[qeta], psi_q_3);

        // const double kernel3 =
        //   coe3 * pow(xi_q[qxi][0], 3. - 2. * power_q_3) *
        //   pow(eta_q[qeta][0], 2. - 2. * power_q_3) *
        //   (1. / (2. - 2. * power_q_zero_3) +
        //    2. * power_q_d_3 / pow(3. - 2. * power_q_zero_3, 2.)) /
        //   pow((unit_q_3[qeta] * B).norm(), 2. + 2. * power_q_3) *
        //   jacobian_q_3;

        const double kernel3 =
          (coe3 * jacobian_q_3 * pow(xi_q[qxi][0], 3. - 2. * power_q_3) *
           pow(eta_q[qeta][0], 2. - 2. * power_q_3)) /
          ((2 - 2. * powers) *
           pow((unit_q_3[qeta] * B).norm(), dim / 2.0 + power_q_3));

        for (unsigned int k = 0; k < be3.n(); ++k)
          for (unsigned int l = 0; l < be3.n(); ++l)
            task.local_matrix(k, l) += kernel3 * psi_q_3[k] * psi_q_3[l] *
                                       quad_xi.weight(qxi) *
                                       quad_eta.weight(qeta) * det;
      }
}

// Only works for constant fractional power
// as well as radius equal to 1.
template <int dim>
void
IntegralFractionalLaplacian<dim>::complement_cells_assembler(
  const typename DoFHandler<dim>::active_cell_iterator &cell,
  ComplementAssemblingScratchData                      &scratch,
  PerTaskData                                          &task)
{
  const unsigned int n_quad_x      = scratch.fev.get_quadrature().size();
  const unsigned int dofs_per_cell = scratch.fev.get_fe().dofs_per_cell;
  const double       radius_square = 1.0;

  task.local_matrix = 0;

  scratch.fev.reinit(cell);
  AssertDimension(task.dof_indices.size(), 3);
  cell->get_dof_indices(task.dof_indices);
  for (unsigned int i = 0; i < 3; ++i)
    task.active_dof_indices[i] = active_dof_index[task.dof_indices[i]];

  QGauss<1>             quad_theta(9);
  std::vector<Point<1>> q_theta(quad_theta.size());
  for (unsigned int q = 0; q < quad_theta.size(); ++q)
    q_theta[q][0] = 2. * numbers::PI * quad_theta.point(q)[0];

  for (unsigned int qx = 0; qx < n_quad_x; ++qx)
    {
      const auto   q_x   = scratch.fev.quadrature_point(qx);
      const auto   JxW   = scratch.fev.JxW(qx);
      const auto   power = prm->fractional_power.value(q_x);
      const double coe   = prm->coefficient.value(q_x);
      double       psi   = 0;
      for (unsigned int qtheta = 0; qtheta < quad_theta.size(); ++qtheta)
        {
          const double polar_sum =
            q_x[0] * cos(q_theta[qtheta][0]) + q_x[1] * sin(q_theta[qtheta][0]);
          const double rho =
            sqrt(polar_sum * polar_sum + radius_square - q_x.square()) -
            polar_sum;
          psi += 1. / (pow(rho, 2. * power) * (2. * power)) *
                 quad_theta.weight(qtheta) * 2. * numbers::PI;
        }
      for (unsigned int k = 0; k < dofs_per_cell; ++k)
        for (unsigned int l = 0; l < dofs_per_cell; ++l)
          {
            task.local_matrix(k, l) += psi * scratch.fev.shape_value(k, qx) *
                                       scratch.fev.shape_value(l, qx) * JxW *
                                       coe;
          }
    }
}

template <int dim>
Tensor<1, dim>
IntegralFractionalLaplacian<dim>::get_power_gradient(const Point<dim> &p) const
{
  Tensor<1, dim> res;
  res[0] = prm->fractional_power_derivative.value(p, 0);
  res[1] = prm->fractional_power_derivative.value(p, 1);
  return res;
}

template class IntegralFractionalLaplacian<2>;
