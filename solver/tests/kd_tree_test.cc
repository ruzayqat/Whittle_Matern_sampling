#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>

#include <gtest/gtest.h>
#include <h2opus.h>
#include <h2opus/util/kdtree.h>

#include <fstream>
#include <iostream>

#include "FractionalVO/h2opus_wrappers.h"

using namespace dealii;

const int dim = 2;

namespace
{
  void
  create_simplex_grid_ball(Triangulation<dim> &triangulation)
  {
    Triangulation<dim> tria_quad;
    GridGenerator::hyper_ball_balanced(tria_quad, Point<dim>(), 1.0);
    tria_quad.refine_global(2);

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

  void
  print_out_level_bounding_boxes(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const int                                 level,
    Triangulation<dim>                       &triangulation)
  {
    std::vector<Point<dim>>    vertices(kdtree.getLevelSize(level) * dim * 2);
    std::vector<CellData<dim>> cells(kdtree.getLevelSize(level));

    int vertex_count = 0;
    int cell_count   = 0;
    for (int node_ind = kdtree.getLevelNodeStartIndex(level);
         node_ind < kdtree.getLevelNodeEndIndex(level);
         ++node_ind)
      {
        Tensor<1, dim> bbox_low;
        Tensor<1, dim> bbox_high;
        for (unsigned int d = 0; d < dim; ++d)
          {
            double low, high;
            kdtree.getBoundingBoxComponent(node_ind, d, low, high);
            bbox_low[d]  = low;
            bbox_high[d] = high;
          }
        CellData<dim> cell_data(dim * 2);
        for (unsigned int i = 0; i < dim * 2; ++i)
          cell_data.vertices[i] = vertex_count + i;
        cells[cell_count] = cell_data;
        cell_count++;
        vertices[vertex_count]     = Point<dim>(bbox_low[0], bbox_low[1]);
        vertices[vertex_count + 1] = Point<dim>(bbox_high[0], bbox_low[1]);
        vertices[vertex_count + 2] = Point<dim>(bbox_low[0], bbox_high[1]);
        vertices[vertex_count + 3] = Point<dim>(bbox_high[0], bbox_high[1]);
        vertex_count               = vertex_count + dim * 2;
      }
    triangulation.create_triangulation(vertices, cells, SubCellData());
  }

  void
  print_out_node_bounding_boxes(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const int                                 node,
    Triangulation<dim>                       &triangulation)
  {
    std::vector<Point<dim>>    vertices(dim * 2);
    std::vector<CellData<dim>> cells(1);

    Tensor<1, dim> bbox_low;
    Tensor<1, dim> bbox_high;
    for (unsigned int d = 0; d < dim; ++d)
      {
        double low, high;
        kdtree.getBoundingBoxComponent(node, d, low, high);
        bbox_low[d]  = low;
        bbox_high[d] = high;
      }
    CellData<dim> cell_data(dim * 2);
    for (unsigned int i = 0; i < dim * 2; ++i)
      cell_data.vertices[i] = i;
    cells[0]    = cell_data;
    vertices[0] = Point<dim>(bbox_low[0], bbox_low[1]);
    vertices[1] = Point<dim>(bbox_high[0], bbox_low[1]);
    vertices[2] = Point<dim>(bbox_low[0], bbox_high[1]);
    vertices[3] = Point<dim>(bbox_high[0], bbox_high[1]);

    triangulation.create_triangulation(vertices, cells, SubCellData());
  }
} // namespace

TEST(KDTreeTest, ConstructKDTree)
{
  Triangulation<dim> tria;
  create_simplex_grid_ball(tria);

  const unsigned int n_active_vertices = get_n_active_points(tria);
  std::cout << "N vertices: " << tria.n_vertices() << std::endl;
  std::cout << "N interior vertices: " << n_active_vertices << std::endl;

  H2OpusWrappers::PointCloud<dim>          point_cloud(tria, n_active_vertices);
  int                                      leaf_size = 16;
  TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(&point_cloud, leaf_size);
  kdtree.buildKDtreeMedianSplit();

  std::cout << "KDtree Info:\n";
  std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
  std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
  std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
  std::cout << "    Level:    ";
  for (int level = 0; level < kdtree.getDepth(); ++level)
    std::cout << " " << kdtree.getLevelSize(level);
  std::cout << std::endl;

  std::ofstream tria_out("tria.vtu");
  GridOut       grid_tria_out;
  grid_tria_out.write_vtu(tria, tria_out);

  for (int level = 0; level < kdtree.getDepth(); ++level)
    {
      Triangulation<dim> clusters;
      print_out_level_bounding_boxes(kdtree, level, clusters);

      std::ofstream out("clusters-" + std::to_string(level) + ".vtu");
      GridOut       grid_out;
      grid_out.write_vtu(clusters, out);
    }

  int level = kdtree.getDepth() - 2;
  std::vector<std::set<typename Triangulation<dim>::active_cell_iterator>>
    vertex_to_cell_map(tria.n_vertices());
  for (const auto &cell : tria.active_cell_iterators())
    for (unsigned int i = 0; i < dim + 1; ++i)
      vertex_to_cell_map[cell->vertex_index(i)].insert(cell);
  H2OpusWrappers::extend_node_bounding_boxes_by_patches<dim>(
    kdtree, vertex_to_cell_map);

  for (int node = kdtree.getLevelNodeStartIndex(level);
       node < kdtree.getLevelNodeEndIndex(level);
       ++node)
    {
      Triangulation<dim> clusters;
      print_out_node_bounding_boxes(kdtree, node, clusters);
      std::ofstream out("extended-clusters" + std::to_string(level) + "-" +
                        std::to_string(node) + ".vtu");
      GridOut       grid_out;
      grid_out.write_vtu(clusters, out);
    }
}

TEST(KDTreeTest, BuildHMatrixStructure)
{
  Triangulation<dim> tria;
  create_simplex_grid_ball(tria);

  const unsigned int n_active_vertices = get_n_active_points(tria);
  std::cout << "N vertices: " << tria.n_vertices() << std::endl;
  std::cout << "N interior vertices: " << n_active_vertices << std::endl;

  H2OpusWrappers::PointCloud<dim>          point_cloud(tria, n_active_vertices);
  int                                      leaf_size = 16;
  TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(&point_cloud, leaf_size);
  kdtree.buildKDtreeMedianSplit();

  std::cout << "KDtree Info:\n";
  std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
  std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
  std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
  std::cout << "    Level:    ";
  for (int level = 0; level < kdtree.getDepth(); ++level)
    std::cout << " " << kdtree.getLevelSize(level);
  std::cout << std::endl;

  std::vector<std::set<typename Triangulation<dim>::active_cell_iterator>>
    vertex_to_cell_map(tria.n_vertices());
  for (const auto &cell : tria.active_cell_iterators())
    for (unsigned int i = 0; i < dim + 1; ++i)
      vertex_to_cell_map[cell->vertex_index(i)].insert(cell);
  H2OpusWrappers::extend_node_bounding_boxes_by_patches<dim>(
    kdtree, vertex_to_cell_map);

  H2Opus_Real                  eta = 1.0;
  H2OpusBoxCenterAdmissibility admissibility(eta);

  HMatrix hmatrix(n_active_vertices, true);
  buildHMatrixStructure(hmatrix, kdtree, admissibility);
}