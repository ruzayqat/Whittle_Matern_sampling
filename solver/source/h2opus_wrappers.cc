#include "FractionalVO/h2opus_wrappers.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>

#include <deal.II/grid/grid_tools.h>

// #include <boost/core/bit.hpp>

#include <h2opus.h>
#include <h2opus/util/kdtree.h>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <tuple>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/variable_kernel.h"

using namespace dealii;

namespace H2OpusWrappers
{
  double
  lagrange_function(double               x0,
                    std::vector<double> &pts,
                    std::vector<double> &weights,
                    int                  slices,
                    int                  d,
                    int                  base_ind)
  {
    double  f = 1.0;
    double *x = &pts[d * slices];

    for (int i = 0; i < slices; i++)
      if (i != base_ind)
        f *= (x0 - x[i]);

    return f * weights[base_ind + d * slices];
  }


  template <int dim>
  double
  get_lagrange_value(const Point<dim>    &p,
                     std::vector<double> &pts,
                     std::vector<double> &weights,
                     int                  slices,
                     int                  slice_index)
  {
    double res       = 1.0;
    int    slice_ind = slice_index;
    for (unsigned int d = 0; d < dim; ++d)
      {
        int base_index = slice_ind % slices;
        res *= lagrange_function(p[d], pts, weights, slices, d, base_index);
        slice_ind /= slices;
      }
    return res;
  }


  template <int dim>
  PointCloud<dim>::PointCloud(const Triangulation<dim> &tria,
                              const unsigned int        n_active_points)
    : n_active_points(n_active_points)
    , tria(tria)
    , inverse_active_vertex_map(tria.n_vertices(),
                                numbers::invalid_unsigned_int)
  {
    // compute the index map for active support points
    active_vertex_map.resize(n_active_points);
    std::vector<bool> boundary_marker(tria.n_vertices(), false);
    if (n_active_points < tria.n_vertices())
      for (const auto &cell : tria.active_cell_iterators())
        {
          if (cell->at_boundary())
            {
              for (unsigned int f = 0; f < dim + 1; ++f)
                if (cell->face(f)->at_boundary())
                  for (unsigned int v = 0; v < dim; ++v)
                    boundary_marker[cell->face(f)->vertex_index(v)] = true;
            }
          if (cell->material_id() == 1)
            {
              for (unsigned int v = 0; v < dim + 1; ++v)
                boundary_marker[cell->vertex_index(v)] = true;
            }
        }


    unsigned int index = 0;
    for (unsigned int i = 0; i < tria.n_vertices(); ++i)
      if (boundary_marker[i] == false)
        {
          active_vertex_map[index]     = i;
          inverse_active_vertex_map[i] = index;
          index++;
        }
    Assert(index == n_active_points,
           ExcMessage("The number of active points does not match."));
  }

  template <int dim>
  double
  PointCloud<dim>::getDataPoint(size_t point_index, int component) const
  {
    return tria.get_vertices()[active_vertex_map[point_index]][component];
  }

  /********************************************************************/


  template <int dim>
  void
  extend_leaf_bounding_boxes_by_patches(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const std::vector<
      std::set<typename Triangulation<dim>::active_cell_iterator>>
      &vertex_to_cell_map)
  {
    const int level = kdtree.getDepth() - 1;
    for (int node_ind = kdtree.getLevelNodeStartIndex(level);
         node_ind < kdtree.getLevelNodeEndIndex(level);
         ++node_ind)
      {
        Point<dim> bbox_low;
        Point<dim> bbox_high;
        for (unsigned int d = 0; d < dim; ++d)
          {
            double low, high;
            kdtree.getBoundingBoxComponent(node_ind, d, low, high);
            bbox_low[d]  = low;
            bbox_high[d] = high;
          }
        auto             points_pair = std::make_pair(bbox_low, bbox_high);
        BoundingBox<dim> bbox(points_pair);


        for (int point_index = kdtree.getNodeStartIndex(node_ind);
             point_index < kdtree.getNodeEndIndex(node_ind);
             ++point_index)
          {
            int *index_ptr = kdtree.getIndexMap() + point_index;
            auto patch_cell_iterators =
              vertex_to_cell_map[dynamic_cast<H2OpusWrappers::PointCloud<dim>
                                                *>(kdtree.getDataSet())
                                   ->get_active_index(*index_ptr)];
            for (const auto &cell : patch_cell_iterators)
              bbox.merge_with(cell->bounding_box());
          }
        DataVector new_bbox_low(dim), new_bbox_high(dim);
        for (unsigned int d = 0; d < dim; ++d)
          {
            new_bbox_low[d]  = bbox.lower_bound(d);
            new_bbox_high[d] = bbox.upper_bound(d);
          }
        kdtree.updateBoundingBox(node_ind, new_bbox_low, new_bbox_high);
      }
  }


  template <int dim>
  void
  extend_node_bounding_boxes_by_patches(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const std::vector<
      std::set<typename Triangulation<dim>::active_cell_iterator>>
      &vertex_to_cell_map)
  {
    // We first extend the bounding boxes for the leaf nodes.
    extend_leaf_bounding_boxes_by_patches<dim>(kdtree, vertex_to_cell_map);

    // Then we update the bounding boxes for the there parents.
    const int depth = kdtree.getDepth();
    if (depth > 1)
      for (int level = depth - 1; level >= 1; --level)
        {
          for (int node_ind = kdtree.getLevelNodeStartIndex(level);
               node_ind < kdtree.getLevelNodeEndIndex(level);
               ++node_ind)
            {
              const int parent_ind = kdtree.getParent(node_ind);

              // Obtain the bounding boxes for a child and its parent.
              Point<dim> bbox_low_parent;
              Point<dim> bbox_high_parent;
              Point<dim> bbox_low_child;
              Point<dim> bbox_high_child;
              for (unsigned int d = 0; d < dim; ++d)
                {
                  double low, high;
                  kdtree.getBoundingBoxComponent(parent_ind, d, low, high);
                  bbox_low_parent[d]  = low;
                  bbox_high_parent[d] = high;
                  kdtree.getBoundingBoxComponent(node_ind, d, low, high);
                  bbox_low_child[d]  = low;
                  bbox_high_child[d] = high;
                }
              auto points_pair_parent =
                std::make_pair(bbox_low_parent, bbox_high_parent);
              BoundingBox<dim> bbox_parent(points_pair_parent);
              auto             points_pair_child =
                std::make_pair(bbox_low_child, bbox_high_child);
              BoundingBox<dim> bbox_child(points_pair_child);

              // Merge the two boxes and update the result to the parent.
              bbox_parent.merge_with(bbox_child);
              DataVector new_bbox_low(dim), new_bbox_high(dim);
              for (unsigned int d = 0; d < dim; ++d)
                {
                  new_bbox_low[d]  = bbox_parent.lower_bound(d);
                  new_bbox_high[d] = bbox_parent.upper_bound(d);
                }
              kdtree.updateBoundingBox(parent_ind, new_bbox_low, new_bbox_high);
            }
        }
  }


  std::vector<int>
  get_kdtree_index_map(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree)
  {
    const int        size = kdtree.getDataSet()->getDataSetSize();
    std::vector<int> kdtree_index_map(size);
    int             *index_map = kdtree.getIndexMap();
    for (int i = 0; i < size; ++i)
      kdtree_index_map[i] = index_map[i];

    return kdtree_index_map;
  }

  std::vector<int>
  get_kdtree_inverse_index_map(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree)
  {
    const int        size = kdtree.getDataSet()->getDataSetSize();
    std::vector<int> kdtree_inverse_index_map(size);
    auto             kdtree_index_map = get_kdtree_index_map(kdtree);
    std::vector<std::pair<int, int>> map(size);
    for (int i = 0; i < size; ++i)
      {
        map[i].first  = kdtree_index_map[i];
        map[i].second = i;
      }
    std::sort(map.begin(),
              map.end(),
              [](std::pair<int, int> &a, std::pair<int, int> &b) {
                return a.first < b.first;
              });
    for (int i = 0; i < size; ++i)
      kdtree_inverse_index_map[i] = map[i].second;
    return kdtree_inverse_index_map;
  }


  /********************************************************************/

  template <typename FunctionGen, int dim>
  BoxEntryFEMGenerator<FunctionGen, dim>::BoxEntryFEMGenerator(
    const DoFHandler<dim> &dh,
    FunctionGen           &gen)
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>(gen)
    , dh(dh)
  {}


  template <typename FunctionGen, int dim>
  void
  BoxEntryFEMGenerator<FunctionGen, dim>::basis_leaf(
    double                                   *leaf,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    int                                       node_index,
    int                                       slices)
  {
    int start, end;
    kdtree.getNodeLimits(node_index, start, end);

    H2OpusDataSet<double> *data_set  = kdtree.getDataSet();
    int                   *index_map = kdtree.getIndexMap() + start;
    int                    num_pts   = end - start;
    int                    rank      = static_cast<int>(std::pow(slices, dim));

    std::vector<double> weights(slices * dim, 1), cheb_pts(slices * dim);

    this->chebyshev_pts(kdtree, node_index, cheb_pts, dim, slices);
    this->lagrange_weights(cheb_pts, weights, dim, slices);

    QWitherdenVincentSimplex<dim> quadrature_formula(
      dynamic_cast<VariableFD<dim> *>(&this->gen)
        ->get_parameter()
        ->quadrature_rules.far_field_degree);
    unsigned int q_size = quadrature_formula.size();

    for (int i = 0; i < num_pts; ++i)
      for (int j = 0; j < rank; ++j)
        leaf[i + j * ld] = 0;

    const auto &vertex_to_cell_map = this->gen.get_vertex_to_cell_map();
    const auto &fe                 = dh.get_fe();
    for (int i = 0; i < num_pts; ++i)
      {
        unsigned int point_tria_index =
          dynamic_cast<H2OpusWrappers::PointCloud<dim> *>(data_set)
            ->get_active_index(index_map[i]);
        auto patch_cell_iterators = vertex_to_cell_map[point_tria_index];
        for (const auto &cell : patch_cell_iterators)
          if (cell->material_id() != 1)
            {
              unsigned int local_index =
                GridTools::get_local_index<dim>(cell, point_tria_index);
              const auto vertices = GridTools::get_cell_vertices<dim>(cell);
              const auto quad =
                quadrature_formula.compute_affine_transformation(vertices);

              for (unsigned int q = 0; q < q_size; ++q)
                {
                  const double U =
                    fe.shape_value(local_index, quadrature_formula.point(q));
                  const double JxW     = quad.weight(q);
                  const auto   q_point = quad.point(q);
                  for (int j = 0; j < rank; ++j)
                    {
                      const double lagrange_value = get_lagrange_value(
                        q_point, cheb_pts, weights, slices, j);
                      leaf[i + j * ld] += U * lagrange_value * JxW;
                    }
                }
            }
      }
  }


  template <typename FunctionGen, int dim>
  void
  BoxEntryFEMGenerator<FunctionGen, dim>::dense_matrix(
    double                                   *m,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
    int                                       u_cluster_index,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
    int                                       v_cluster_index)
  {
    int u_start, u_end, v_start, v_end;
    u_kdtree.getNodeLimits(u_cluster_index, u_start, u_end);
    v_kdtree.getNodeLimits(v_cluster_index, v_start, v_end);

    int  rows = u_end - u_start, cols = v_end - v_start;
    int *u_index_map = u_kdtree.getIndexMap() + u_start;
    int *v_index_map = v_kdtree.getIndexMap() + v_start;

    for (int i = 0; i < rows; i++)
      {
        int i_vertex_index =
          dynamic_cast<H2OpusWrappers::PointCloud<dim> *>(u_kdtree.getDataSet())
            ->get_active_index(u_index_map[i]);
        for (int j = 0; j < cols; j++)
          {
            int j_vertex_index =
              dynamic_cast<H2OpusWrappers::PointCloud<dim> *>(
                v_kdtree.getDataSet())
                ->get_active_index(v_index_map[j]);
            m[i + j * ld] = this->gen(i_vertex_index, j_vertex_index);
          }
      }
  }


  template <typename FunctionGen, int dim>
  BoxEntryQuadGenerator<FunctionGen, dim>::BoxEntryQuadGenerator(
    FunctionGen &gen)
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>(gen)
  {}

  template <typename FunctionGen, int dim>
  void
  BoxEntryQuadGenerator<FunctionGen, dim>::dense_matrix(
    double                                   *m,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
    int                                       u_cluster_index,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
    int                                       v_cluster_index)
  {
    int u_start, u_end, v_start, v_end;
    u_kdtree.getNodeLimits(u_cluster_index, u_start, u_end);
    v_kdtree.getNodeLimits(v_cluster_index, v_start, v_end);

    int  rows = u_end - u_start, cols = v_end - v_start;
    int *u_index_map = u_kdtree.getIndexMap() + u_start;
    int *v_index_map = v_kdtree.getIndexMap() + v_start;

    for (int i = 0; i < rows; i++)
      {
        int        i_ind = u_index_map[i];
        const auto u_cell =
          dynamic_cast<H2OpusWrappers::QuadraturePointCloud<dim> *>(
            u_kdtree.getDataSet())
            ->get_cell(i_ind);
        const auto u_point =
          dynamic_cast<H2OpusWrappers::QuadraturePointCloud<dim> *>(
            u_kdtree.getDataSet())
            ->get_point(i_ind);
        for (int j = 0; j < cols; j++)
          {
            int        j_ind = v_index_map[j];
            const auto v_cell =
              dynamic_cast<H2OpusWrappers::QuadraturePointCloud<dim> *>(
                v_kdtree.getDataSet())
                ->get_cell(j_ind);
            const auto v_point =
              dynamic_cast<H2OpusWrappers::QuadraturePointCloud<dim> *>(
                v_kdtree.getDataSet())
                ->get_point(j_ind);
            m[i + j * ld] = this->gen(u_point, u_cell, v_point, v_cell);
          }
      }
  }

  /********************************************************************/
  template <typename FunctionGen, int dim>
  BoxEntrySharedQuadGenerator<FunctionGen, dim>::BoxEntrySharedQuadGenerator(
    FunctionGen            &gen,
    const std::vector<int> *node_region)
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>(gen)
    , node_region(node_region)
  {}


  namespace
  {
    // Coupling matrix of an admissible block with the kernel of the region
    // pair (a, b): gen.region_kernel(x, y, a, b) at the tensor Chebyshev
    // nodes of the two cluster boxes (layout as BoxEntryGen::coupling_matrix).
    template <typename Generator>
    void
    region_pair_coupling_matrix(
      Generator                                &entry_gen,
      double                                   *coupling,
      const int                                 ld,
      TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
      const int                                 u_cluster_index,
      TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
      const int                                 v_cluster_index,
      const int                                 slices,
      const int                                 region_u,
      const int                                 region_v)
    {
      const int dim  = u_kdtree.getDim();
      const int rank = static_cast<int>(std::pow(slices, dim));
      std::vector<double> u_cheb(slices * dim), v_cheb(slices * dim);
      std::vector<double> u_point(dim), v_point(dim);
      entry_gen.chebyshev_pts(u_kdtree, u_cluster_index, u_cheb, dim, slices);
      entry_gen.chebyshev_pts(v_kdtree, v_cluster_index, v_cheb, dim, slices);

      // batched evaluation (squared distances of all node pairs at once)
      if (entry_gen.gen.region_kernel_r2(nullptr,
                                         nullptr,
                                         0,
                                         (unsigned int)region_u,
                                         (unsigned int)region_v))
        {
        std::vector<double> up((size_t)rank * dim), vp((size_t)rank * dim);
        for (int i = 0; i < rank; ++i)
          {
            int s = i, t = i;
            for (int d = 0; d < dim; ++d)
              {
                up[(size_t)i * dim + d] = u_cheb[s % slices + d * slices];
                vp[(size_t)i * dim + d] = v_cheb[t % slices + d * slices];
                s /= slices;
                t /= slices;
              }
          }
        std::vector<double> r2((size_t)rank * rank), val((size_t)rank * rank);
        for (int j = 0; j < rank; ++j)
          for (int i = 0; i < rank; ++i)
            {
              double s = 0;
              for (int d = 0; d < dim; ++d)
                {
                  const double e =
                    up[(size_t)i * dim + d] - vp[(size_t)j * dim + d];
                  s += e * e;
                }
              r2[i + (size_t)rank * j] = s;
            }
        if (entry_gen.gen.region_kernel_r2(r2.data(),
                                           val.data(),
                                           r2.size(),
                                           (unsigned int)region_u,
                                           (unsigned int)region_v))
          {
            for (int j = 0; j < rank; ++j)
              for (int i = 0; i < rank; ++i)
                coupling[i + (size_t)j * ld] =
                  r2[i + (size_t)rank * j] > 0 ? val[i + (size_t)rank * j] : 0;
            return;
          }
      }

      for (int i = 0; i < rank; ++i)
        {
          int s = i;
          for (int d = 0; d < dim; ++d)
            {
              u_point[d] = u_cheb[s % slices + d * slices];
              s /= slices;
            }
          for (int j = 0; j < rank; ++j)
            {
              int t = j;
              for (int d = 0; d < dim; ++d)
                {
                  v_point[d] = v_cheb[t % slices + d * slices];
                  t /= slices;
                }
              coupling[i + j * ld] =
                entry_gen.gen.region_kernel(u_point.data(),
                                            v_point.data(),
                                            (unsigned int)region_u,
                                            (unsigned int)region_v);
            }
        }
    }
  } // namespace


  template <typename FunctionGen, int dim>
  void
  BoxEntrySharedQuadGenerator<FunctionGen, dim>::coupling_matrix(
    double                                   *coupling,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
    int                                       u_cluster_index,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
    int                                       v_cluster_index,
    int                                       slices)
  {
    if (node_region == nullptr)
      {
        BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>::coupling_matrix(
          coupling,
          ld,
          u_kdtree,
          u_cluster_index,
          v_kdtree,
          v_cluster_index,
          slices);
        return;
      }
    const int a = (*node_region)[u_cluster_index];
    const int b = (*node_region)[v_cluster_index];
    AssertThrow(a >= 0 && b >= 0,
                ExcMessage("admissible block between mixed-region clusters"));
    region_pair_coupling_matrix(*this,
                                coupling,
                                ld,
                                u_kdtree,
                                u_cluster_index,
                                v_kdtree,
                                v_cluster_index,
                                slices,
                                a,
                                b);
  }

  template <typename FunctionGen, int dim>
  void
  BoxEntrySharedQuadGenerator<FunctionGen, dim>::dense_matrix(
    double                                   *m,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
    int                                       u_cluster_index,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
    int                                       v_cluster_index)
  {
    int u_start, u_end, v_start, v_end;
    u_kdtree.getNodeLimits(u_cluster_index, u_start, u_end);
    v_kdtree.getNodeLimits(v_cluster_index, v_start, v_end);

    int  rows = u_end - u_start, cols = v_end - v_start;
    int *u_index_map = u_kdtree.getIndexMap() + u_start;
    int *v_index_map = v_kdtree.getIndexMap() + v_start;

    // Region-aware tree: the two leaves have one region each and the plain
    // kernel of that pair is used for all pairs of points (0 at r = 0), so the
    // block is one batched evaluation per row (TestParameters::fast_kernel_r2).
    if (node_region != nullptr && !this->gen.get_exclude_attached_cells())
      {
        const int a = (*node_region)[u_cluster_index];
        const int b = (*node_region)[v_cluster_index];
        if (a >= 0 && b >= 0 &&
            this->gen.region_kernel_r2(nullptr, nullptr, 0, a, b))
          {
            H2OpusDataSet<double> *u_set = u_kdtree.getDataSet();
            H2OpusDataSet<double> *v_set = v_kdtree.getDataSet();
            std::vector<double>    vx((size_t)cols * dim), r2(cols), g(cols);
            for (int j = 0; j < cols; ++j)
              for (unsigned int d = 0; d < dim; ++d)
                vx[(size_t)j * dim + d] = v_set->getDataPoint(v_index_map[j], d);
            for (int i = 0; i < rows; ++i)
              {
                double x[dim];
                for (unsigned int d = 0; d < dim; ++d)
                  x[d] = u_set->getDataPoint(u_index_map[i], d);
                for (int j = 0; j < cols; ++j)
                  {
                    double s = 0;
                    for (unsigned int d = 0; d < dim; ++d)
                      {
                        const double e = x[d] - vx[(size_t)j * dim + d];
                        s += e * e;
                      }
                    r2[j] = s;
                  }
                this->gen.region_kernel_r2(r2.data(), g.data(), cols, a, b);
                for (int j = 0; j < cols; ++j)
                  m[i + (size_t)j * ld] = r2[j] > 0 ? g[j] : 0;
              }
            return;
          }
      }

    for (int i = 0; i < rows; i++)
      {
        int        i_ind = u_index_map[i];
        const auto u_cell =
          dynamic_cast<H2OpusWrappers::SharedQuadraturePointCloud<dim> *>(
            u_kdtree.getDataSet())
            ->get_cell(i_ind);
        const auto u_point =
          dynamic_cast<H2OpusWrappers::SharedQuadraturePointCloud<dim> *>(
            u_kdtree.getDataSet())
            ->get_point(i_ind);
        for (int j = 0; j < cols; j++)
          {
            int        j_ind = v_index_map[j];
            const auto v_cell =
              dynamic_cast<H2OpusWrappers::SharedQuadraturePointCloud<dim> *>(
                v_kdtree.getDataSet())
                ->get_cell(j_ind);
            const auto v_point =
              dynamic_cast<H2OpusWrappers::SharedQuadraturePointCloud<dim> *>(
                v_kdtree.getDataSet())
                ->get_point(j_ind);
            m[i + j * ld] = this->gen(u_point, u_cell, v_point, v_cell);
          }
      }
  }

  /********************************************************************/

  template <int dim>
  KernelFEM<dim>::KernelFEM(const DoFHandler<dim> &dh)
    : dh(dh)
    , mapping(dh.get_fe())
  {
    const auto &tria = dh.get_triangulation();
    vertex_to_cell_map.resize(tria.n_vertices());
    vertex_to_dof_map.resize(dh.n_dofs());
    dof_to_vertex_map.resize(dh.n_dofs());

    std::vector<types::global_dof_index> local_indices(dim + 1);
    for (const auto &cell : dh.active_cell_iterators())
      {
        cell->get_dof_indices(local_indices);
        for (unsigned int i = 0; i < dim + 1; ++i)
          {
            vertex_to_cell_map[cell->vertex_index(i)].insert(cell);
            vertex_to_dof_map[cell->vertex_index(i)] = local_indices[i];
            dof_to_vertex_map[local_indices[i]]      = cell->vertex_index(i);
          }
      }
  }

  template <int dim>
  double
  KernelFEM<dim>::operator()(double *, double *) const
  {
    Assert(false, ExcMessage("Kernel evaluation is not implemented."));
    return 0;
  }

  template <int dim>
  double
  KernelFEM<dim>::operator()(int, int) const
  {
    Assert(false, ExcMessage("Kernel evaluation is not implemented."));
    return 0;
  }


  template class PointCloud<2>;
  template void
  extend_leaf_bounding_boxes_by_patches<2>(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &,
    const std::vector<std::set<typename Triangulation<2>::active_cell_iterator>>
      &);
  template void
  extend_node_bounding_boxes_by_patches<2>(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &,
    const std::vector<std::set<typename Triangulation<2>::active_cell_iterator>>
      &);


  template <int dim>
  QuadraturePointCloud<dim>::QuadraturePointCloud(const DoFHandler<dim>    &dh,
                                                  const FiniteElement<dim> &fe,
                                                  const Mapping<dim> &mapping,
                                                  const Quadrature<dim> &quad)
    : dh(dh)
    , fe(fe)
    , mapping(mapping)
    , quad(quad)
    , n_quad_points(dh.get_triangulation().n_active_cells() * quad.size())
  {
    quad_points.resize(n_quad_points);
    quad_weights.reinit(n_quad_points);
    quad_to_cell.resize(n_quad_points);
    FEValues<dim> fev(fe, quad, update_quadrature_points | update_JxW_values);
    for (const auto &cell : dh.active_cell_iterators())
      {
        fev.reinit(cell);
        unsigned int index_start =
          cell->global_active_cell_index() * quad.size();
        for (unsigned int q = 0; q < quad.size(); ++q)
          {
            quad_points[index_start + q]  = fev.quadrature_point(q);
            quad_weights[index_start + q] = fev.JxW(q);
            quad_to_cell[index_start + q] = cell;
          }
      }
  }


  template <int dim>
  double
  QuadraturePointCloud<dim>::getDataPoint(size_t point_index,
                                          int    component) const
  {
    return quad_points[point_index][component];
  }



  template <int dim>
  HierarchicalMatrix<dim>::HierarchicalMatrix(
    const std::shared_ptr<TestParameters<dim>> prm)
    : prm(prm)
    , hmatrix(0, true)
  {}

  template <int dim>
  void
  HierarchicalMatrix<dim>::initialize(
    DoFHandler<dim>                         &dh,
    PointCloud<dim>                          point_cloud,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree,
    KernelFEM<dim>                          &generator,
    H2OpusBoxCenterAdmissibility            &admissibility,
    const bool                               print_usage_and_structure)
  {
    extend_node_bounding_boxes_by_patches<dim>(
      kdtree, generator.get_vertex_to_cell_map());

    hmatrix.n = point_cloud.getDataSetSize();
    buildHMatrixStructure(hmatrix, kdtree, admissibility);
    std::vector<int> level_slices(kdtree.getDepth(),
                                  prm->hmatrix_parameters.n_slices);
    H2OpusWrappers::BoxEntryFEMGenerator<KernelFEM<dim>, dim> entry_generator(
      dh, generator);
    generateHMatrixEntries(hmatrix, kdtree, entry_generator, level_slices);

    if (print_usage_and_structure)
      {
        printf(
          "Hmatrix memory usage before compression: %g (dense) %g (low rank) %g GB (total)\n",
          hmatrix.getDenseMemoryUsage(),
          hmatrix.getLowRankMemoryUsage(),
          hmatrix.getDenseMemoryUsage() + hmatrix.getLowRankMemoryUsage());
        outputEps(hmatrix, "structure.eps");
      }

    // generate the indices mappings
    vertex_to_dof_map         = generator.get_vertex_to_dof_map();
    dof_to_vertex_map         = generator.get_dof_to_vertex_map();
    active_vertex_map         = point_cloud.get_active_vertex_map();
    inverse_active_vertex_map = point_cloud.get_inverse_active_vertex_map();
    index_map                 = H2OpusWrappers::get_kdtree_index_map(kdtree);
    inverse_index_map = H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);
  }

  template <int dim>
  void
  HierarchicalMatrix<dim>::vmult(Vector<double>       &dst,
                                 const Vector<double> &src) const
  {
    const unsigned int n_active_dofs = hmatrix.n;

    thrust::host_vector<H2Opus_Real> thrust_src(n_active_dofs);
    thrust::host_vector<H2Opus_Real> thrust_dst(n_active_dofs);
    for (unsigned int i = 0; i < n_active_dofs; ++i)
      thrust_src[i] = src[vertex_to_dof_map[active_vertex_map[index_map[i]]]];

    h2opusHandle_t h2opus_handle;
    h2opusCreateHandle(&h2opus_handle);
    fillArray(vec_ptr(thrust_dst),
              n_active_dofs,
              0,
              h2opus_handle->getMainStream(),
              H2OPUS_HWTYPE_CPU);

    HMatrix hm = hmatrix;
    hgemv(H2Opus_NoTrans,
          1.0,
          hm,
          vec_ptr(thrust_src),
          n_active_dofs,
          0.0,
          vec_ptr(thrust_dst),
          n_active_dofs,
          1,
          h2opus_handle);

    for (unsigned int i = 0; i < src.size(); ++i)
      {
        unsigned int index = inverse_active_vertex_map[dof_to_vertex_map[i]];
        if (index != numbers::invalid_unsigned_int)
          dst[i] = thrust_dst[inverse_index_map[index]];
      }
    h2opusDestroyHandle(h2opus_handle);
  }

  template <int dim>
  void
  HierarchicalMatrix<dim>::vmult_add(Vector<double>       &dst,
                                     const Vector<double> &src) const
  {
    const unsigned int n_active_dofs = hmatrix.n;

    thrust::host_vector<H2Opus_Real> thrust_src(n_active_dofs);
    thrust::host_vector<H2Opus_Real> thrust_dst(n_active_dofs);
    for (unsigned int i = 0; i < n_active_dofs; ++i)
      thrust_src[i] = src[vertex_to_dof_map[active_vertex_map[index_map[i]]]];

    h2opusHandle_t h2opus_handle;
    h2opusCreateHandle(&h2opus_handle);
    fillArray(vec_ptr(thrust_dst),
              n_active_dofs,
              0,
              h2opus_handle->getMainStream(),
              H2OPUS_HWTYPE_CPU);

    HMatrix hm = hmatrix;
    hgemv(H2Opus_NoTrans,
          1.0,
          hm,
          vec_ptr(thrust_src),
          n_active_dofs,
          0.0,
          vec_ptr(thrust_dst),
          n_active_dofs,
          1,
          h2opus_handle);

    for (unsigned int i = 0; i < src.size(); ++i)
      dst[i] += thrust_dst
        [inverse_index_map[inverse_active_vertex_map[dof_to_vertex_map[i]]]];

    h2opusDestroyHandle(h2opus_handle);
  }


  template <int dim>
  Vector<double>
  compute_kernel_values_on_quad_points(
    const std::shared_ptr<TestParameters<dim>> prm,
    DoFHandler<dim>                           &dh,
    Mapping<dim>                              &mapping,
    Quadrature<dim>                           &quadrature_formula)
  {
    QuadraturePointCloud<dim> point_cloud(dh,
                                          dh.get_fe(),
                                          mapping,
                                          quadrature_formula);
    const unsigned int        n_points = point_cloud.getDataSetSize();
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
      &point_cloud, prm->fmm_parameters.n_bodies_per_leaf);
    kdtree.buildKDtreeMedianSplit();

    std::cout << "KDtree Info:\n";
    std::cout << "    Leaf size: " << kdtree.getLeafSize() << std::endl;
    std::cout << "    Dimension: " << kdtree.getDim() << std::endl;
    std::cout << "    Depth:     " << kdtree.getDepth() << std::endl;
    std::cout << "    Level:    ";
    for (int level = 0; level < kdtree.getDepth(); ++level)
      std::cout << " " << kdtree.getLevelSize(level);
    std::cout << std::endl;

    VariableQuadFD<dim>          generator(prm);
    H2OpusBoxCenterAdmissibility admissibility(prm->hmatrix_parameters.eta);

    HMatrix hmatrix(n_points, true);
    buildHMatrixStructure(hmatrix, kdtree, admissibility);

    std::vector<int> level_slices(kdtree.getDepth(),
                                  prm->hmatrix_parameters.n_slices);
    H2OpusWrappers::BoxEntryQuadGenerator<VariableQuadFD<dim>, dim>
      entry_generator(generator);
    generateHMatrixEntries(hmatrix, kdtree, entry_generator, level_slices);

    printf(
      "Hmatrix memory usage before compression: %g (dense) %g (low rank) %g GB (total)\n",
      hmatrix.getDenseMemoryUsage(),
      hmatrix.getLowRankMemoryUsage(),
      hmatrix.getDenseMemoryUsage() + hmatrix.getLowRankMemoryUsage());

    outputEps(hmatrix, "quadrature_structure.eps");

    std::vector<int> index_map = H2OpusWrappers::get_kdtree_index_map(kdtree);
    std::vector<int> inverse_index_map =
      H2OpusWrappers::get_kdtree_inverse_index_map(kdtree);

    h2opusHandle_t h2opus_handle;
    h2opusCreateHandle(&h2opus_handle);

    int num_vectors = 1;
    int n           = hmatrix.n;

    const auto &quad_weights = point_cloud.get_quadrature_weights();

    thrust::host_vector<H2Opus_Real> x(n * num_vectors, 1),
      y(n * num_vectors, 0);
    for (size_t i = 0; i < x.size(); i++)
      x[i] = quad_weights[index_map[i]];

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
    Vector<double> quad_values(n_points);
    for (unsigned int i = 0; i < n_points; ++i)
      quad_values[i] = y[inverse_index_map[i]];

    h2opusDestroyHandle(h2opus_handle);

    return quad_values;
  }


  template <int dim>
  SharedQuadraturePointCloud<dim>::SharedQuadraturePointCloud(
    double             *points_and_weights,
    const unsigned int  n_quad_points,
    const unsigned int  quad_size,
    Triangulation<dim> &tria)
    : points_and_weights(points_and_weights)
    , n_quad_points(n_quad_points)
    , quad_size(quad_size)
  {
    cell_map.resize(tria.n_active_cells());
    unsigned int count = 0;
    for (auto &cell : tria.active_cell_iterators())
      {
        cell_map[count] = cell;
        count++;
      }
  }


  template <int dim>
  double
  SharedQuadraturePointCloud<dim>::getDataPoint(size_t point_index,
                                                int    component) const
  {
    return points_and_weights[(dim + 1) * point_index + component];
  }

  namespace
  {
    bool
    is_in_node_bounding_box(
      const typename Triangulation<2>::active_cell_iterator &cell,
      TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU>              &kdtree,
      int                                                    node_ind)
    {
      Point<2> bbox_low;
      Point<2> bbox_high;
      for (unsigned int d = 0; d < 2; ++d)
        {
          double low, high;
          kdtree.getBoundingBoxComponent(node_ind, d, low, high);
          bbox_low[d]  = low;
          bbox_high[d] = high;
        }
      auto           points_pair = std::make_pair(bbox_low, bbox_high);
      BoundingBox<2> bbox(points_pair);
      for (const auto v : cell->vertex_indices())
        if (bbox.point_inside(cell->vertex(v)))
          return true;
      return false;
    }

    void
    get_rank_in_bit(const typename Triangulation<2>::active_cell_iterator &cell,
                    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                    const unsigned int                        n_rank_level,
                    const unsigned int                        level,
                    int                                       node,
                    std::bitset<16>                          &bit_rank)
    {
      int head_child = kdtree.getHeadChild(node);
      int next_child = kdtree.getNextChild(head_child);

      if (is_in_node_bounding_box(cell, kdtree, head_child))
        {
          bit_rank[n_rank_level - level - 1] = false;
          if (level == n_rank_level - 1)
            return;
          else
            get_rank_in_bit(
              cell, kdtree, n_rank_level, level + 1, head_child, bit_rank);
        }
      else
        {
          bit_rank[n_rank_level - level - 1] = true;
          if (level == n_rank_level - 1)
            return;
          else
            get_rank_in_bit(
              cell, kdtree, n_rank_level, level + 1, next_child, bit_rank);
        }
      return;
    }
  } // namespace


  template <int dim>
  void
  serial_grid_partitioner(Triangulation<dim> &tria_serial,
                          const MPI_Comm      mpi_comm,
                          const std::shared_ptr<TestParameters<dim>> prm,
                          const unsigned int)
  {
    (void)prm;
    const unsigned int n = Utilities::MPI::n_mpi_processes(mpi_comm);
    // The KD-tree partition assigns each cell to a rank through a bit path of
    // length log2(n), so the number of MPI ranks must be a power of two; the
    // distributed H2OPUS matrices rely on the same structure.  Check this in
    // all build types: with a non-power-of-two rank count the Release build
    // used to produce an inconsistent partition and deadlock later on.
    AssertThrow(n && !(n & (n - 1)),
                ExcMessage("The number of MPI ranks (" + std::to_string(n) +
                           ") must be a power of 2 for the H2OPUS KD-tree "
                           "partition (use e.g. 8, 16, 32 or 64 ranks)."));

    const unsigned int              n_vertices = tria_serial.n_vertices();
    H2OpusWrappers::PointCloud<dim> point_cloud(tria_serial, n_vertices);
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree(
      &point_cloud, prm->hmatrix_parameters.leaf_size);
    kdtree.buildKDtreeMedianSplit();

    int n_rank_level = (int)log2(n);

    for (const auto &cell : tria_serial.active_cell_iterators())
      {
        std::bitset<16> cell_bit_set; // log2(n_ranks) <= 16 (was 6: UB for > 64 ranks)
        get_rank_in_bit(cell,
                        kdtree,
                        n_rank_level,
                        0,
                        kdtree.getLevelNodeStartIndex(0),
                        cell_bit_set);
        cell->set_subdomain_id(cell_bit_set.to_ulong());
      }
  }


  /********************************************************************/
  // Region-aware cluster trees
  /********************************************************************/

  std::vector<std::vector<int>>
  get_kdtree_level_groups(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                          const int                                 level)
  {
    AssertThrow(level >= 0 && level < kdtree.getDepth(),
                ExcMessage("kd-tree level " + std::to_string(level) +
                           " does not exist (depth " +
                           std::to_string(kdtree.getDepth()) + ")"));
    const int                    *imap = kdtree.getIndexMap();
    std::vector<std::vector<int>> groups;
    for (int node = kdtree.getLevelNodeStartIndex(level);
         node < kdtree.getLevelNodeEndIndex(level);
         ++node)
      {
        int s, e;
        kdtree.getNodeLimits(node, s, e);
        groups.emplace_back(imap + s, imap + e);
      }
    return groups;
  }


  RegionClusterTree
  build_region_cluster_tree(const H2OpusDataSet<double>         &points,
                            const std::vector<int>              &region,
                            const std::vector<std::vector<int>> &groups,
                            const unsigned int                   leaf_size)
  {
    const int    dim = points.getDimension();
    const size_t n   = points.getDataSetSize();
    const size_t G   = groups.size();
    AssertThrow(G >= 1 && (G & (G - 1)) == 0,
                ExcMessage("the number of top-level groups must be a power of 2"));
    AssertThrow(region.size() == n, ExcMessage("one region label per point"));
    AssertThrow(leaf_size >= 1, ExcMessage("leaf size must be positive"));

    // points of every region in every group (regions sorted by label)
    std::vector<std::map<int, std::vector<int>>> members(G);
    size_t                                       total = 0;
    for (size_t g = 0; g < G; ++g)
      {
        for (const int i : groups[g])
          members[g][region[i]].push_back(i);
        total += groups[g].size();
      }
    AssertThrow(total == n, ExcMessage("the groups must partition the points"));

    // leaf slots per group: enough for leaves of at most leaf_size points of
    // one region in every group, rounded up to a power of two (complete tree)
    size_t need = 1;
    for (size_t g = 0; g < G; ++g)
      {
        size_t s = 0;
        for (const auto &m : members[g])
          s += (m.second.size() + leaf_size - 1) / leaf_size;
        need = std::max(need, s);
      }
    size_t S = 1;
    while (S < need)
      S *= 2;

    RegionClusterTree tree;
    tree.order.reserve(n);
    tree.leaf_offsets.reserve(G * S + 1);
    tree.leaf_offsets.push_back(0);

    // segment of a region inside the slot range of the current node:
    // its slot range [lo, hi) in the group and its points in the node
    struct Segment
    {
      int              region;
      size_t           lo, hi;
      std::vector<int> pts;
    };
    const auto coordinate = [&](const int i, const int d) {
      return points.getDataPoint(i, d);
    };
    const auto longest_dimension = [&](const std::vector<int> &p) {
      int    best = 0;
      double span = -1;
      for (int d = 0; d < dim; ++d)
        {
          double lo = std::numeric_limits<double>::max(), hi = -lo;
          for (const int i : p)
            {
              lo = std::min(lo, coordinate(i, d));
              hi = std::max(hi, coordinate(i, d));
            }
          if (hi - lo > span)
            {
              span = hi - lo;
              best = d;
            }
        }
      return best;
    };

    std::function<void(size_t, size_t, std::vector<Segment> &)> assign =
      [&](const size_t a, const size_t b, std::vector<Segment> &segs) {
        if (b - a == 1)
          {
            AssertThrow(segs.size() == 1 && !segs[0].pts.empty(),
                        ExcMessage("region cluster tree: leaf without a "
                                   "single non-empty region"));
            tree.order.insert(tree.order.end(),
                              segs[0].pts.begin(),
                              segs[0].pts.end());
            tree.leaf_offsets.push_back(tree.order.size());
            return;
          }
        const size_t         mid = (a + b) / 2;
        std::vector<Segment> left, right;
        for (auto &s : segs)
          {
            const size_t ls =
              std::min(mid, s.hi) > std::max(a, s.lo) ?
                std::min(mid, s.hi) - std::max(a, s.lo) :
                0;
            const size_t rs =
              std::min(b, s.hi) > std::max(mid, s.lo) ?
                std::min(b, s.hi) - std::max(mid, s.lo) :
                0;
            if (rs == 0)
              left.push_back(std::move(s));
            else if (ls == 0)
              right.push_back(std::move(s));
            else
              {
                // proportional geometric split (the median split if ls == rs)
                const size_t m = s.pts.size();
                size_t       k = (size_t)std::llround((double)m * ls / (ls + rs));
                k              = std::max(ls, std::min(k, m - rs));
                const int d    = longest_dimension(s.pts);
                std::nth_element(s.pts.begin(),
                                 s.pts.begin() + k,
                                 s.pts.end(),
                                 [&](const int i, const int j) {
                                   const double ci = coordinate(i, d);
                                   const double cj = coordinate(j, d);
                                   return ci < cj || (ci == cj && i < j);
                                 });
                Segment sl{s.region, s.lo, s.hi, {}};
                Segment sr{s.region, s.lo, s.hi, {}};
                sl.pts.assign(s.pts.begin(), s.pts.begin() + k);
                sr.pts.assign(s.pts.begin() + k, s.pts.end());
                left.push_back(std::move(sl));
                right.push_back(std::move(sr));
              }
          }
        assign(a, mid, left);
        assign(mid, b, right);
      };

    for (size_t g = 0; g < G; ++g)
      {
        // slots per region: at least ceil(m_r / leaf_size); the remaining
        // slots go one by one to the region with the largest leaves (at most
        // one slot per point)
        struct Entry
        {
          int    region;
          size_t m, slots;
        };
        std::vector<Entry> entries;
        size_t             used = 0;
        for (const auto &m : members[g])
          {
            const size_t s = (m.second.size() + leaf_size - 1) / leaf_size;
            entries.push_back({m.first, m.second.size(), s});
            used += s;
          }
        AssertThrow(!entries.empty(), ExcMessage("empty top-level group"));
        for (size_t extra = S - used; extra > 0; --extra)
          {
            int    best = -1;
            double load = 0;
            for (size_t e = 0; e < entries.size(); ++e)
              if (entries[e].slots < entries[e].m &&
                  (double)entries[e].m / entries[e].slots > load)
                {
                  load = (double)entries[e].m / entries[e].slots;
                  best = e;
                }
            AssertThrow(best >= 0,
                        ExcMessage("region cluster tree: a top-level group has "
                                   "fewer points than leaves"));
            entries[best].slots++;
          }
        // contiguous slot ranges, larger ranges first (fewer mixed nodes)
        std::stable_sort(entries.begin(),
                         entries.end(),
                         [](const Entry &x, const Entry &y) {
                           return x.slots > y.slots;
                         });
        std::vector<Segment> segs;
        size_t               lo = 0;
        for (const auto &e : entries)
          {
            segs.push_back({e.region, lo, lo + e.slots, members[g][e.region]});
            lo += e.slots;
          }
        assign(0, S, segs);
      }
    AssertThrow(tree.order.size() == n && tree.leaf_offsets.size() == G * S + 1,
                ExcMessage("region cluster tree: inconsistent partition"));
    return tree;
  }


  std::vector<int>
  compute_node_regions(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                       const std::vector<int>                   &region)
  {
    const int        depth = kdtree.getDepth();
    std::vector<int> node_region(kdtree.getLevelNodeEndIndex(depth - 1), -1);
    const int       *imap = kdtree.getIndexMap();
    for (int node = kdtree.getLevelNodeStartIndex(depth - 1);
         node < kdtree.getLevelNodeEndIndex(depth - 1);
         ++node)
      {
        int s, e;
        kdtree.getNodeLimits(node, s, e);
        int r = (e > s) ? region[imap[s]] : -1;
        for (int k = s + 1; k < e && r >= 0; ++k)
          if (region[imap[k]] != r)
            r = -1;
        node_region[node] = r;
      }
    for (int level = depth - 2; level >= 0; --level)
      for (int node = kdtree.getLevelNodeStartIndex(level);
           node < kdtree.getLevelNodeEndIndex(level);
           ++node)
        {
          int  child = kdtree.getHeadChild(node);
          int  r     = node_region[child];
          bool pure  = (r >= 0);
          for (child = kdtree.getNextChild(child); child != H2OPUS_EMPTY_NODE;
               child = kdtree.getNextChild(child))
            pure = pure && (node_region[child] == r);
          node_region[node] = pure ? r : -1;
        }
    return node_region;
  }


  void
  build_region_kdtree(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                      RegionClusterTree                        &tree,
                      const std::vector<int>                   &region)
  {
    kdtree.buildKDtreeFromLeafPartition(tree.order, tree.leaf_offsets);
    tree.node_region = compute_node_regions(kdtree, region);
  }


  void
  inflate_degenerate_bounding_boxes(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const double                              min_width)
  {
    const int dim   = kdtree.getDim();
    const int depth = kdtree.getDepth();
    for (int node = 0; node < kdtree.getLevelNodeEndIndex(depth - 1); ++node)
      {
        DataVector low(dim), high(dim);
        bool       changed = false;
        for (int d = 0; d < dim; ++d)
          {
            double lo, hi;
            kdtree.getBoundingBoxComponent(node, d, lo, hi);
            if (hi - lo < min_width)
              {
                const double c = 0.5 * (lo + hi);
                lo             = c - 0.5 * min_width;
                hi             = c + 0.5 * min_width;
                changed        = true;
              }
            low[d]  = lo;
            high[d] = hi;
          }
        if (changed)
          kdtree.updateBoundingBox(node, low, high);
      }
  }


  template <int dim>
  VertexPieceCloud<dim>::VertexPieceCloud(const Triangulation<dim> &tria)
    : vertices(tria.get_vertices())
  {
    std::map<std::pair<unsigned int, int>,
             std::vector<std::pair<cell_iterator, unsigned int>>>
      pieces;
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->material_id() != 1)
        for (const auto v : cell->vertex_indices())
          pieces[{cell->vertex_index(v), (int)cell->user_index()}]
            .emplace_back(cell, v);
    // Vertices without interior cells (exterior buffer) get one empty piece
    // (a zero row, as in the vertex H2 matrix), so that every vertex keeps a
    // row and the MPI branches keep the vertices of the grid partitioner.
    // Its region is the smallest user index of its cells.
    std::vector<int> has_piece(vertices.size(), 0);
    for (const auto &p : pieces)
      has_piece[p.first.first] = 1;
    std::vector<int> min_ui(vertices.size(), std::numeric_limits<int>::max());
    for (const auto &cell : tria.active_cell_iterators())
      for (const auto v : cell->vertex_indices())
        min_ui[cell->vertex_index(v)] =
          std::min(min_ui[cell->vertex_index(v)], (int)cell->user_index());
    for (unsigned int v = 0; v < vertices.size(); ++v)
      if (!has_piece[v])
        pieces[{v,
                min_ui[v] == std::numeric_limits<int>::max() ? 0 : min_ui[v]}];
    piece_vertex.reserve(pieces.size());
    piece_region.reserve(pieces.size());
    piece_cells.reserve(pieces.size());
    for (auto &p : pieces)
      {
        piece_vertex.push_back(p.first.first);
        piece_region.push_back(p.first.second);
        piece_cells.push_back(std::move(p.second));
      }
  }


  template <int dim>
  void
  extend_bounding_boxes_by_piece_cells(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const VertexPieceCloud<dim>              &cloud)
  {
    const int  depth = kdtree.getDepth();
    const int *imap  = kdtree.getIndexMap();
    const auto get_box = [&](const int node) {
      Point<dim> lo, hi;
      for (unsigned int d = 0; d < dim; ++d)
        kdtree.getBoundingBoxComponent(node, d, lo[d], hi[d]);
      return BoundingBox<dim>(std::make_pair(lo, hi));
    };
    const auto set_box = [&](const int node, const BoundingBox<dim> &box) {
      DataVector lo(dim), hi(dim);
      for (unsigned int d = 0; d < dim; ++d)
        {
          lo[d] = box.lower_bound(d);
          hi[d] = box.upper_bound(d);
        }
      kdtree.updateBoundingBox(node, lo, hi);
    };
    for (int node = kdtree.getLevelNodeStartIndex(depth - 1);
         node < kdtree.getLevelNodeEndIndex(depth - 1);
         ++node)
      {
        BoundingBox<dim> box = get_box(node);
        int              s, e;
        kdtree.getNodeLimits(node, s, e);
        for (int k = s; k < e; ++k)
          for (const auto &ca : cloud.piece_cells[imap[k]])
            box.merge_with(ca.first->bounding_box());
        set_box(node, box);
      }
    for (int level = depth - 2; level >= 0; --level)
      for (int node = kdtree.getLevelNodeStartIndex(level);
           node < kdtree.getLevelNodeEndIndex(level);
           ++node)
        {
          BoundingBox<dim> box = get_box(node);
          for (int child = kdtree.getHeadChild(node);
               child != H2OPUS_EMPTY_NODE;
               child = kdtree.getNextChild(child))
            box.merge_with(get_box(child));
          set_box(node, box);
        }
  }


  template <typename FunctionGen, int dim>
  BoxEntryPieceGenerator<FunctionGen, dim>::BoxEntryPieceGenerator(
    FunctionGen                 &gen,
    const VertexPieceCloud<dim> &cloud,
    const std::vector<int>      &node_region)
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>(gen)
    , cloud(cloud)
    , node_region(node_region)
  {}


  template <typename FunctionGen, int dim>
  void
  BoxEntryPieceGenerator<FunctionGen, dim>::basis_leaf(
    double                                   *leaf,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    int                                       node_index,
    int                                       slices)
  {
    int start, end;
    kdtree.getNodeLimits(node_index, start, end);
    const int *index_map = kdtree.getIndexMap() + start;
    const int  num_pts   = end - start;
    const int  rank      = static_cast<int>(std::pow(slices, dim));

    std::vector<double> weights(slices * dim, 1), cheb_pts(slices * dim);
    this->chebyshev_pts(kdtree, node_index, cheb_pts, dim, slices);
    this->lagrange_weights(cheb_pts, weights, dim, slices);

    const unsigned int  nq = this->gen.get_quadrature().size();
    std::vector<double> l1(dim * slices);
    for (int i = 0; i < num_pts; ++i)
      {
        for (int j = 0; j < rank; ++j)
          leaf[i + j * ld] = 0;
        for (const auto &ca : cloud.piece_cells[index_map[i]])
          {
            const unsigned int q0 = ca.first->global_active_cell_index() * nq;
            for (unsigned int q = 0; q < nq; ++q)
              {
                const Point<dim> &x = this->gen.quadrature_point(q0 + q);
                const double      f =
                  this->gen.shape_value(ca.second, q) *
                  this->gen.quadrature_weight(q0 + q);
                for (unsigned int d = 0; d < dim; ++d)
                  for (int s = 0; s < slices; ++s)
                    l1[d * slices + s] =
                      lagrange_function(x[d], cheb_pts, weights, slices, d, s);
                for (int j = 0; j < rank; ++j)
                  {
                    int    idx = j;
                    double v   = f;
                    for (unsigned int d = 0; d < dim; ++d)
                      {
                        v *= l1[d * slices + idx % slices];
                        idx /= slices;
                      }
                    leaf[i + j * ld] += v;
                  }
              }
          }
      }
  }


  template <typename FunctionGen, int dim>
  void
  BoxEntryPieceGenerator<FunctionGen, dim>::dense_matrix(
    double                                   *m,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
    int                                       u_cluster_index,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
    int                                       v_cluster_index)
  {
    int u_start, u_end, v_start, v_end;
    u_kdtree.getNodeLimits(u_cluster_index, u_start, u_end);
    v_kdtree.getNodeLimits(v_cluster_index, v_start, v_end);
    const int  rows  = u_end - u_start, cols = v_end - v_start;
    const int *u_map = u_kdtree.getIndexMap() + u_start;
    const int *v_map = v_kdtree.getIndexMap() + v_start;
    for (int j = 0; j < cols; ++j)
      for (int i = 0; i < rows; ++i)
        m[i + (size_t)j * ld] = 0;

    // Distinct cells of the row (column) pieces with the pieces and local
    // vertex indices that use them: the kernel of every cell pair is
    // evaluated once per block and applied to all its vertex pairs.
    using cell_iterator = typename VertexPieceCloud<dim>::cell_iterator;
    struct CellUse
    {
      const cell_iterator                      *cell;
      std::vector<std::pair<int, unsigned int>> uses; // (row/col, vertex)
    };
    const auto collect = [&](const int *map, const int count) {
      // (cell index, row/col, local vertex, cell iterator)
      std::vector<std::tuple<unsigned int, int, unsigned int, const cell_iterator *>>
        t;
      for (int k = 0; k < count; ++k)
        for (const auto &ca : cloud.piece_cells[map[k]])
          t.emplace_back(ca.first->global_active_cell_index(),
                         k,
                         ca.second,
                         &ca.first);
      std::sort(t.begin(), t.end());
      std::vector<CellUse> cells;
      for (size_t k = 0; k < t.size(); ++k)
        {
          if (k == 0 || std::get<0>(t[k]) != std::get<0>(t[k - 1]))
            cells.push_back({std::get<3>(t[k]), {}});
          cells.back().uses.emplace_back(std::get<1>(t[k]), std::get<2>(t[k]));
        }
      return cells;
    };
    const std::vector<CellUse> row_cells = collect(u_map, rows);
    const std::vector<CellUse> col_cells = collect(v_map, cols);

    const unsigned int  nq = this->gen.get_quadrature().size();
    std::vector<double> phi((dim + 1) * nq);
    for (unsigned int a = 0; a < (unsigned int)(dim + 1); ++a)
      for (unsigned int q = 0; q < nq; ++q)
        phi[a * nq + q] = this->gen.shape_value(a, q);

    // Column quadrature points in one array for the batched kernel
    // evaluation (TestParameters::fast_kernel_r2), used when all column
    // cells (and all row cells) have one user index, which holds for the
    // single-region leaves of the region-aware tree.
    const size_t        ncq = col_cells.size() * nq;
    std::vector<double> cx(ncq * dim), cw(ncq), r2(ncq), gk(ncq);
    bool                batch = !col_cells.empty() && !row_cells.empty();
    const unsigned int  uc0   = batch ? (*col_cells[0].cell)->user_index() : 0;
    const unsigned int  ur0   = batch ? (*row_cells[0].cell)->user_index() : 0;
    for (size_t c = 0; c < col_cells.size(); ++c)
      {
        const unsigned int cq0 = (*col_cells[c].cell)->global_active_cell_index() * nq;
        batch = batch && ((*col_cells[c].cell)->user_index() == uc0);
        for (unsigned int p = 0; p < nq; ++p)
          {
            const Point<dim> &y = this->gen.quadrature_point(cq0 + p);
            for (unsigned int d = 0; d < dim; ++d)
              cx[(c * nq + p) * dim + d] = y[d];
            cw[c * nq + p] = this->gen.quadrature_weight(cq0 + p);
          }
      }
    for (const auto &rc : row_cells)
      batch = batch && ((*rc.cell)->user_index() == ur0);
    batch = batch && this->gen.region_kernel_r2(nullptr, nullptr, 0, ur0, uc0);

    // Attached (vertex-sharing) cell pairs belong to the Duffy near field and
    // are skipped.  The cluster boxes contain the cells of their pieces, so
    // there are none if the boxes are disjoint (most dense blocks); otherwise
    // compare cached vertex indices.
    const bool separated =
      h2opusBBoxDist<double, H2OPUS_HWTYPE_CPU>(&u_kdtree,
                                                u_cluster_index,
                                                v_cluster_index) > 0;
    std::vector<unsigned int> col_vtx(col_cells.size() * (dim + 1));
    if (!separated)
      for (size_t c = 0; c < col_cells.size(); ++c)
        for (unsigned int v = 0; v < (unsigned int)(dim + 1); ++v)
          col_vtx[c * (dim + 1) + v] = (*col_cells[c].cell)->vertex_index(v);

    std::vector<double> t(cols);
    std::vector<char>   attached(col_cells.size(), 0);
    for (const auto &rc : row_cells)
      {
        const cell_iterator &rcell = *rc.cell;
        const unsigned int   rq0   = rcell->global_active_cell_index() * nq;
        const unsigned int   ur    = rcell->user_index();
        if (!separated)
          {
            unsigned int rv[dim + 1];
            for (unsigned int v = 0; v < (unsigned int)(dim + 1); ++v)
              rv[v] = rcell->vertex_index(v);
            for (size_t c = 0; c < col_cells.size(); ++c)
              {
                bool shared = false;
                for (unsigned int v = 0; v < (unsigned int)(dim + 1); ++v)
                  for (unsigned int w = 0; w < (unsigned int)(dim + 1); ++w)
                    shared = shared || (rv[v] == col_vtx[c * (dim + 1) + w]);
                attached[c] = shared;
              }
          }
        for (unsigned int q = 0; q < nq; ++q)
          {
            const Point<dim> &x = this->gen.quadrature_point(rq0 + q);
            std::fill(t.begin(), t.end(), 0.0);
            if (batch)
              {
                for (size_t k = 0; k < ncq; ++k)
                  {
                    double s = 0;
                    for (unsigned int d = 0; d < dim; ++d)
                      {
                        const double e = x[d] - cx[k * dim + d];
                        s += e * e;
                      }
                    r2[k] = s;
                  }
                this->gen.region_kernel_r2(r2.data(), gk.data(), ncq, ur, uc0);
                for (size_t c = 0; c < col_cells.size(); ++c)
                  {
                    if (attached[c])
                      continue;
                    for (unsigned int p = 0; p < nq; ++p)
                      {
                        const double g = gk[c * nq + p] * cw[c * nq + p];
                        for (const auto &use : col_cells[c].uses)
                          t[use.first] += g * phi[use.second * nq + p];
                      }
                  }
              }
            for (size_t c = 0; c < col_cells.size() && !batch; ++c)
              {
                if (attached[c])
                  continue;
                const auto        &cc    = col_cells[c];
                const unsigned int cq0 =
                  (*cc.cell)->global_active_cell_index() * nq;
                const unsigned int uc = (*cc.cell)->user_index();
                for (unsigned int p = 0; p < nq; ++p)
                  {
                    const double g =
                      this->gen.point_kernel(x,
                                             this->gen.quadrature_point(cq0 +
                                                                        p),
                                             ur,
                                             uc) *
                      this->gen.quadrature_weight(cq0 + p);
                    for (const auto &use : cc.uses)
                      t[use.first] += g * phi[use.second * nq + p];
                  }
              }
            const double w = this->gen.quadrature_weight(rq0 + q);
            for (const auto &use : rc.uses)
              {
                const double f   = phi[use.second * nq + q] * w;
                double      *row = m + use.first;
                for (int j = 0; j < cols; ++j)
                  row[(size_t)j * ld] += f * t[j];
              }
          }
      }
  }


  template <typename FunctionGen, int dim>
  void
  BoxEntryPieceGenerator<FunctionGen, dim>::coupling_matrix(
    double                                   *coupling,
    int                                       ld,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
    int                                       u_cluster_index,
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
    int                                       v_cluster_index,
    int                                       slices)
  {
    const int a = node_region[u_cluster_index];
    const int b = node_region[v_cluster_index];
    AssertThrow(a >= 0 && b >= 0,
                ExcMessage("admissible block between mixed-region clusters"));
    region_pair_coupling_matrix(*this,
                                coupling,
                                ld,
                                u_kdtree,
                                u_cluster_index,
                                v_kdtree,
                                v_cluster_index,
                                slices,
                                a,
                                b);
  }


  template double
  get_lagrange_value<2>(const Point<2> &,
                        std::vector<double> &,
                        std::vector<double> &,
                        int,
                        int);

  template double
  get_lagrange_value<3>(const Point<3> &,
                        std::vector<double> &,
                        std::vector<double> &,
                        int,
                        int);

  template struct BoxEntryFEMGenerator<KernelFEM<2>, 2>;
  template struct BoxEntryFEMGenerator<KernelFEM<3>, 3>;

  template struct BoxEntryFEMGenerator<VariableFD<2>, 2>;
  template struct BoxEntryFEMGenerator<VariableFD<3>, 3>;

  template struct BoxEntryQuadGenerator<VariableQuadFD<2>, 2>;
  template struct BoxEntryQuadGenerator<VariableQuadFD<3>, 3>;

  template struct BoxEntrySharedQuadGenerator<VariableQuadFD<2>, 2>;
  template struct BoxEntrySharedQuadGenerator<VariableQuadFD<3>, 3>;

  template class VertexPieceCloud<2>;
  template void
  extend_bounding_boxes_by_piece_cells<2>(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &,
    const VertexPieceCloud<2> &);
  template struct BoxEntryPieceGenerator<VariableFD<2>, 2>;

  template class KernelFEM<2>;
  template class KernelFEM<3>;
  template class HierarchicalMatrix<2>;
  template class HierarchicalMatrix<3>;

  template class QuadraturePointCloud<2>;
  template class QuadraturePointCloud<3>;

  template class SharedQuadraturePointCloud<2>;
  template class SharedQuadraturePointCloud<3>;

  template Vector<double>
  compute_kernel_values_on_quad_points<2>(
    const std::shared_ptr<TestParameters<2>>,
    DoFHandler<2> &,
    Mapping<2> &,
    Quadrature<2> &);

  template Vector<double>
  compute_kernel_values_on_quad_points<3>(
    const std::shared_ptr<TestParameters<3>>,
    DoFHandler<3> &,
    Mapping<3> &,
    Quadrature<3> &);

  template void
  serial_grid_partitioner<2>(Triangulation<2> &,
                             const MPI_Comm,
                             const std::shared_ptr<TestParameters<2>>,
                             const unsigned int);

} // namespace H2OpusWrappers
