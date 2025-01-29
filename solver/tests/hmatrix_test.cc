#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>

#include <gtest/gtest.h>
#include <h2opus.h>
#include <h2opus/util/kdtree.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/h2_integral_fractional_laplacian.h"
#include "FractionalVO/h2opus_wrappers.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/variable_kernel.h"

using namespace dealii;

const int dim = 2;

namespace
{
  template <int dim>
  class MatGen
  {
  public:
    VariableFD<dim>                  gen;
    H2OpusWrappers::PointCloud<dim> &cloud;
    int                             *index_map;

    MatGen(VariableFD<dim>                 &func_gen,
           H2OpusWrappers::PointCloud<dim> &pt_cloud,
           int                             *map)
      : gen(func_gen)
      , cloud(pt_cloud)
    {
      this->index_map = map;
    }

    H2Opus_Real
    generateEntry(int i, int j)
    {
      int index_i = index_map[i], index_j = index_map[j];
      return gen(cloud.get_active_index(index_i),
                 cloud.get_active_index(index_j));
    }
  };


  void
  create_test_triangulation(Triangulation<dim> &triangulation)
  {
    Triangulation<dim> tria_quad;
    GridGenerator::hyper_ball_balanced(tria_quad, Point<dim>(), 1.0);
    tria_quad.refine_global(1);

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
  }

  unsigned int
  get_n_active_points(Triangulation<dim> &triangulation)
  {
    std::vector<bool> boundary_marker(triangulation.n_vertices(), false);
    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->at_boundary())
        for (unsigned int f = 0; f < dim + 1; ++f)
          if (cell->face(f)->at_boundary())
            for (unsigned int v = 0; v < dim; ++v)
              boundary_marker[cell->face(f)->vertex_index(v)] = true;

    unsigned int n_active_points = 0;
    for (unsigned int i = 0; i < triangulation.n_vertices(); ++i)
      if (boundary_marker[i] == false)
        n_active_points++;

    return n_active_points;
  }

  template <int dim>
  void
  get_level_one_patch(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    const std::vector<std::set<typename DoFHandler<dim>::active_cell_iterator>>
      &vertex_to_cell_map,
    std::set<typename DoFHandler<dim>::active_cell_iterator>
      &level_one_patch_iterators)
  {
    const unsigned int                   n_dofs_per_cell = dim + 1;
    std::vector<types::global_dof_index> dof_indices(n_dofs_per_cell);
    cell->get_dof_indices(dof_indices);

    for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
      {
        level_one_patch_iterators.insert(
          vertex_to_cell_map[dof_indices[i]].begin(),
          vertex_to_cell_map[dof_indices[i]].end());
      }
  }
} // namespace

TEST(HMatrixTest, Error)
{
  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/hmatrix_test.prm",
                  RESOURCE_DIR "/tests/used_hmatrix_test.prm");

  Triangulation<dim> tria;
  create_test_triangulation(tria);
  DoFHandler<dim>  dh(tria);
  FE_SimplexP<dim> fe(1);
  MappingFE<dim>   mapping(FE_SimplexP<dim>(1));
  dh.distribute_dofs(fe);
  QWitherdenVincentSimplex<dim> quadrature_formula(2);
  const unsigned int            n_active_vertices = get_n_active_points(tria);
  std::cout << "N vertices: " << tria.n_vertices() << std::endl;
  std::cout << "N interior vertices: " << n_active_vertices << std::endl;
  for (unsigned int kk = 2; kk < 21; ++kk)
    {
      prm->hmatrix_parameters.n_slices = kk;
      H2OpusWrappers::HierarchicalMatrix<dim> hm(prm);

      H2OpusWrappers::PointCloud<dim> point_cloud(tria, n_active_vertices);
      TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
        &point_cloud, prm->hmatrix_parameters.leaf_size);
      kdtree.buildKDtreeMedianSplit();
      // std::cout << "KDtree Info:\n";
      // std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
      // std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
      // std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
      // std::cout << "    Level:    ";
      // for (int level = 0; level < kdtree.getDepth(); ++level)
      //   std::cout << " " << kdtree.getLevelSize(level);
      // std::cout << std::endl;

      VariableFD<dim>              generator(dh, quadrature_formula, prm);
      H2OpusBoxCenterAdmissibility admissibility(prm->hmatrix_parameters.eta);
      hm.initialize(dh, point_cloud, kdtree, generator, admissibility, false);
      auto &hmatrix = hm.get_hmatrix();

      {
        // Create h2opus handle
        h2opusHandle_t h2opus_handle;
        h2opusCreateHandle(&h2opus_handle);

        // Check the approximation error by testing a small portion p of the
        // dense matrix vector product
        MatGen<dim> mat_gen(generator,
                            point_cloud,
                            &hmatrix.u_basis_tree.index_map[0]);
        // H2Opus_Real p = 0.1;

        H2Opus_Real max_approx_err = 0;

        // Generate random input for the hgemv
        int num_vectors = 1;
        int n           = hmatrix.n;

        thrust::host_vector<H2Opus_Real> x(n * num_vectors, 1),
          y(n * num_vectors, 0);
        for (size_t i = 0; i < x.size(); i++)
          x[i] = 1.0;

        fillArray(vec_ptr(y),
                  n * num_vectors,
                  0,
                  h2opus_handle->getMainStream(),
                  H2OPUS_HWTYPE_CPU);
        hgemv(H2Opus_NoTrans,
              1.0,
              hmatrix,
              vec_ptr(x),
              n,
              0.0,
              vec_ptr(y),
              n,
              num_vectors,
              h2opus_handle);
        for (int i = 0; i < num_vectors; i++)
          {
            H2Opus_Real *y1 = vec_ptr(y) + i * n;
            H2Opus_Real *x1 = vec_ptr(x) + i * n;

            H2Opus_Real approx_err =
              getHgemvApproximationInfinityError(n, mat_gen, y1, x1);
            // std::cout << "Approximation error " << i << " :" << approx_err
            //           << std::endl;
            max_approx_err = std::max(max_approx_err, approx_err);
          }
        // double max_approx_err =
        //   getApproximationError<MatGen<dim>>(hmatrix, mat_gen);
        printf("CPU Max approx error at %d   %e\n", kk, max_approx_err);
      }
    }
}

TEST(HMatrixTest, ConstructHMatrix)
{
  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/hmatrix_test.prm",
                  RESOURCE_DIR "/tests/used_hmatrix_test.prm");

  Triangulation<dim> tria;
  create_test_triangulation(tria);
  DoFHandler<dim>  dh(tria);
  FE_SimplexP<dim> fe(1);
  MappingFE<dim>   mapping(FE_SimplexP<dim>(1));
  dh.distribute_dofs(fe);
  QWitherdenVincentSimplex<dim> quadrature_formula(2);

  const unsigned int n_active_vertices = get_n_active_points(tria);
  std::cout << "N vertices: " << tria.n_vertices() << std::endl;
  std::cout << "N interior vertices: " << n_active_vertices << std::endl;

  H2OpusWrappers::PointCloud<dim>          point_cloud(tria, n_active_vertices);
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

  VariableFD<dim> generator(dh, quadrature_formula, prm);
  H2OpusWrappers::extend_node_bounding_boxes_by_patches<dim>(
    kdtree, generator.get_vertex_to_cell_map());

  H2OpusBoxCenterAdmissibility admissibility(prm->hmatrix_parameters.eta);

  HMatrix hmatrix(n_active_vertices, true);
  buildHMatrixStructure(hmatrix, kdtree, admissibility);

  std::vector<int> level_slices(kdtree.getDepth(),
                                prm->hmatrix_parameters.n_slices);

  H2OpusWrappers::BoxEntryFEMGenerator<VariableFD<dim>, dim> entry_generator(
    dh, generator);
  generateHMatrixEntries(hmatrix, kdtree, entry_generator, level_slices);

  printf(
    "Hmatrix memory usage before compression: %g (dense) %g (low rank) %g GB (total)\n",
    hmatrix.getDenseMemoryUsage(),
    hmatrix.getLowRankMemoryUsage(),
    hmatrix.getDenseMemoryUsage() + hmatrix.getLowRankMemoryUsage());

  outputEps(hmatrix, "structure.eps");

  // Create h2opus handle
  h2opusHandle_t h2opus_handle;
  h2opusCreateHandle(&h2opus_handle);

  // Check the approximation error by testing a small portion p of the dense
  // matrix vector product
  MatGen<dim> mat_gen(generator,
                      point_cloud,
                      &hmatrix.u_basis_tree.index_map[0]);
  H2Opus_Real p = 1.0;

  H2Opus_Real max_approx_err = 0;

  // Generate random input for the hgemv
  int num_vectors = 1;
  int n           = hmatrix.n;

  thrust::host_vector<H2Opus_Real> x(n * num_vectors, 1), y(n * num_vectors, 0);
  for (size_t i = 0; i < x.size(); i++)
    x[i] = 1.0;

  fillArray(vec_ptr(y),
            n * num_vectors,
            0,
            h2opus_handle->getMainStream(),
            H2OPUS_HWTYPE_CPU);
  hgemv(H2Opus_NoTrans,
        1.0,
        hmatrix,
        vec_ptr(x),
        n,
        0.0,
        vec_ptr(y),
        n,
        num_vectors,
        h2opus_handle);
  for (int i = 0; i < num_vectors; i++)
    {
      H2Opus_Real *y1 = vec_ptr(y) + i * n;
      H2Opus_Real *x1 = vec_ptr(x) + i * n;

      H2Opus_Real approx_err =
        getHgemvApproximationError(n, mat_gen, p, y1, x1);
      std::cout << "Approximation error " << i << " :" << approx_err
                << std::endl;
      max_approx_err = std::max(max_approx_err, approx_err);
    }
  printf("CPU Max approx error = %e\n", max_approx_err);
}

TEST(HMatrixTest, FMM)
{
  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/hmatrix_test.prm",
                  RESOURCE_DIR "/tests/used_hmatrix_test.prm");

  Triangulation<dim> tria;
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

    GridGenerator::convert_hypercube_to_simplex_mesh(tria_quad, tria);
  }
  DoFHandler<dim>               dh(tria);
  FE_SimplexP<dim>              fe(1);
  MappingFE<dim>                mapping(FE_SimplexP<dim>(1));
  QWitherdenVincentSimplex<dim> quadrature_formula(2);
  dh.distribute_dofs(fe);

  const auto quad_values = H2OpusWrappers::compute_kernel_values_on_quad_points(
    prm, dh, mapping, quadrature_formula);

  auto fmm_app_values = quad_values;

  // check
  // verity the the above computation
  std::vector<double>                  required_values(quad_values.size(), 0.0);
  unsigned int                         dofs_per_cell = fe.dofs_per_cell;
  std::vector<types::global_dof_index> local_dofs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dofs_prime(dofs_per_cell);

  FEValues<dim> fev(fe,
                    quadrature_formula,
                    update_quadrature_points | update_JxW_values);

  for (const auto &cell : dh.active_cell_iterators())
    {
      fev.reinit(cell);
      cell->get_dof_indices(local_dofs);
      unsigned int            cell_index = cell->global_active_cell_index();
      std::vector<Point<dim>> cell_quad_points(fev.get_quadrature_points());
      for (const auto &cell_prime : dh.active_cell_iterators())
        {
          cell_prime->get_dof_indices(local_dofs_prime);
          bool is_cells_attached = false;
          for (unsigned int vi = 0; vi < dofs_per_cell; ++vi)
            {
              for (unsigned int vj = 0; vj < dofs_per_cell; ++vj)
                {
                  if (cell->vertex_index(vi) == cell_prime->vertex_index(vj))
                    is_cells_attached = true;
                }
            }

          if (is_cells_attached == false)
            {
              fev.reinit(cell_prime);
              for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
                {
                  unsigned int q_index =
                    cell_index * quadrature_formula.size() + q;
                  const auto q_point = cell_quad_points[q];
                  double     q_power = prm->fractional_power.value(q_point);
                  for (unsigned int p = 0; p < quadrature_formula.size(); ++p)
                    {
                      const auto p_point = fev.quadrature_point(p);
                      double     p_power = prm->fractional_power.value(p_point);
                      auto       dx      = q_point;

                      dx -= p_point;
                      double norm_dx = dx.norm();
                      if (norm_dx != 0.0)
                        required_values[q_index] +=
                          fev.JxW(p) / pow(norm_dx, dim + q_power + p_power);
                    }
                }
            }
        }
    }

  for (unsigned int i = 0; i < (required_values.size() / 10); ++i)
    std::cout << required_values[i] << "  " << fmm_app_values[i] << "   "
              << quad_values[i] << std::endl;
}