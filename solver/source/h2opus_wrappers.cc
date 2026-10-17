#include "FractionalVO/h2opus_wrappers.h"

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>

#include <deal.II/grid/grid_tools.h>

// #include <boost/core/bit.hpp>

#include <h2opus.h>
#include <h2opus/util/kdtree.h>

#include <bitset>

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
    FunctionGen &gen)
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>(gen)
  {}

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
                    std::bitset<6>                           &bit_rank)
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
        std::bitset<6> cell_bit_set;
        get_rank_in_bit(cell,
                        kdtree,
                        n_rank_level,
                        0,
                        kdtree.getLevelNodeStartIndex(0),
                        cell_bit_set);
        cell->set_subdomain_id(cell_bit_set.to_ulong());
      }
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
