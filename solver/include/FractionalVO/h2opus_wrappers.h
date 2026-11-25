#pragma once

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/tria.h>

#include <h2opus.h>
#include <h2opus/util/boxentrygen.h>
#include <h2opus/util/kdtree.h>

#include "FractionalVO/parameter.h"

namespace H2OpusWrappers
{
  typedef typename VectorContainer<H2OPUS_HWTYPE_CPU, double>::type DataVector;

  double
  lagrange_function(double               x0,
                    std::vector<double> &pts,
                    std::vector<double> &weights,
                    int                  slices,
                    int                  d,
                    int                  base_ind);

  template <int dim>
  double
  get_lagrange_value(const dealii::Point<dim> &p,
                     std::vector<double>      &pts,
                     std::vector<double>      &weights,
                     int                       slices,
                     int                       slice_index);


  template <int dim>
  void
  extend_leaf_bounding_boxes_by_patches(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const std::vector<
      std::set<typename dealii::Triangulation<dim>::active_cell_iterator>>
      &vertex_to_cell_map);

  template <int dim>
  void
  extend_node_bounding_boxes_by_patches(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const std::vector<
      std::set<typename dealii::Triangulation<dim>::active_cell_iterator>>
      &vertex_to_cell_map);



  template <int dim>
  class PointCloud : public H2OpusDataSet<double>
  {
  public:
    PointCloud(const dealii::Triangulation<dim> &tria,
               const unsigned int                n_active_points);

    ~PointCloud() = default;

    size_t
    getDataSetSize() const override
    {
      return n_active_points;
    }

    int
    getDimension() const override
    {
      return dim;
    }

    virtual double
    getDataPoint(size_t point_index, int component) const override;

    const dealii::Triangulation<dim> &
    getTriangulation() const
    {
      return tria;
    }

    unsigned int
    get_active_index(const int point_index) const
    {
      return active_vertex_map[point_index];
    }

    std::vector<unsigned int>
    get_active_vertex_map() const
    {
      return active_vertex_map;
    }

    std::vector<unsigned int>
    get_inverse_active_vertex_map()
    {
      return inverse_active_vertex_map;
    }

  private:
    unsigned int                      n_active_points;
    const dealii::Triangulation<dim> &tria;
    std::vector<unsigned int>         active_vertex_map;
    std::vector<unsigned int>         inverse_active_vertex_map;
  };

  std::vector<int>
  get_kdtree_index_map(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree);

  std::vector<int>
  get_kdtree_inverse_index_map(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree);


  template <typename FunctionGen, int dim>
  struct BoxEntryFEMGenerator
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>
  {
  public:
    BoxEntryFEMGenerator(const dealii::DoFHandler<dim> &dh, FunctionGen &gen);

    virtual void
    basis_leaf(double                                   *leaf,
               int                                       ld,
               TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
               int                                       node_index,
               int                                       slices) override;


    virtual void
    dense_matrix(double                                   *m,
                 int                                       ld,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                 int                                       u_cluster_index,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                 int v_cluster_index) override;

  protected:
    const dealii::DoFHandler<dim> &dh;
  };


  template <typename FunctionGen, int dim>
  struct BoxEntryQuadGenerator
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>
  {
  public:
    BoxEntryQuadGenerator(FunctionGen &gen);

    virtual void
    dense_matrix(double                                   *m,
                 int                                       ld,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                 int                                       u_cluster_index,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                 int v_cluster_index) override;
  };


  template <typename FunctionGen, int dim>
  struct BoxEntrySharedQuadGenerator
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>
  {
  public:
    // node_region (optional): region label of every kd-tree node (-1 if the
    // node mixes regions, see RegionClusterTree).  When given, the coupling
    // matrices of the admissible blocks are evaluated with the kernel of the
    // region pair of the two clusters (FunctionGen::region_kernel) instead of
    // the global kernel FunctionGen::operator()(double *, double *).
    BoxEntrySharedQuadGenerator(FunctionGen            &gen,
                                const std::vector<int> *node_region = nullptr);

    virtual void
    dense_matrix(double                                   *m,
                 int                                       ld,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                 int                                       u_cluster_index,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                 int v_cluster_index) override;

    // Hides BoxEntryGen::coupling_matrix (the H2OPUS construction routines
    // are templates on the entry generator type, so this one is called).
    void
    coupling_matrix(double                                   *coupling,
                    int                                       ld,
                    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                    int                                       u_cluster_index,
                    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                    int                                       v_cluster_index,
                    int                                       slices);

  protected:
    const std::vector<int> *node_region;
  };


  // -------------------------------------------------------------------------
  // Region-aware H2 matrices for piecewise-constant (s, kappa) on regions
  // (cells grouped by user_index).  The kernel gamma(x, y) is smooth only for
  // x and y inside one region each, with the parameters of the region pair
  // (beta = (s_a + s_b) / 2, kappa = (kappa_a + kappa_b) / 2), so admissible
  // (low-rank) blocks are only allowed between clusters that contain points of
  // a single region each, and their coupling matrices use the kernel of that
  // region pair.
  // -------------------------------------------------------------------------

  // Complete binary cluster tree whose leaves contain points of one region
  // only.  The first levels split geometrically into the given groups (e.g.
  // the nodes of the level of a median-split kd-tree that defines the MPI
  // branches, so that the distribution over the ranks is unchanged); below
  // them every group is cut into contiguous single-region ranges of leaf
  // slots (region before geometry), and the points of a region are distributed
  // over its slots by geometric splits proportional to the slot counts
  // (median splits inside single-region subtrees).  Every leaf has at most
  // leaf_size points of one region; nodes that straddle two region ranges are
  // the only mixed nodes.
  struct RegionClusterTree
  {
    std::vector<int> order;        // kd-tree index map
    std::vector<int> leaf_offsets; // leaf j: order[leaf_offsets[j] .. [j+1])
    std::vector<int> node_region;  // per kd-tree node: region, -1 if mixed
  };

  RegionClusterTree
  build_region_cluster_tree(const H2OpusDataSet<double>         &points,
                            const std::vector<int>              &region,
                            const std::vector<std::vector<int>> &groups,
                            const unsigned int                   leaf_size);

  // Point sets of the nodes of one level of a kd-tree.
  std::vector<std::vector<int>>
  get_kdtree_level_groups(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                          const int                                 level);

  // Import the tree into an (unbuilt) kd-tree over the same data set and
  // compute RegionClusterTree::node_region.
  void
  build_region_kdtree(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                      RegionClusterTree                        &tree,
                      const std::vector<int>                   &region);

  // Region label of every kd-tree node (-1 if its points mix regions).
  std::vector<int>
  compute_node_regions(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
                       const std::vector<int>                   &region);

  // Widen bounding-box sides shorter than min_width (single points or
  // collinear points), whose Chebyshev nodes would coincide.
  void
  inflate_degenerate_bounding_boxes(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const double                              min_width);

  // Admissibility of a pair of single-region clusters:
  //   max(diam_u, diam_v) <= eta * dist(box_u, box_v)
  // and |u| |v| > min_entries.  H2OpusBoxEdgeAdmissibility bounds only the
  // smaller diameter, which is enough when the clusters of a level have
  // similar sizes (median splits); in a region tree a small region fragment
  // can face a large cluster on the same level, and the Chebyshev
  // interpolation in the larger box needs the larger diameter to be bounded
  // too.  The size condition (min_entries = rank^2, the size of a coupling
  // matrix) keeps blocks that are smaller than their coupling matrix dense
  // (exact, and cheaper to store, build and apply).
  class RegionBoxEdgeAdmissibility : public H2OpusAdmissibility
  {
  public:
    RegionBoxEdgeAdmissibility(const double            eta,
                               const std::vector<int> &node_region,
                               const double            min_entries = 0)
      : eta(eta)
      , node_region(node_region)
      , min_entries(min_entries)
    {}

    bool
    operator()(TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> *kd_tree,
               int                                       node_index_u,
               int                                       node_index_v) override
    {
      if (node_region[node_index_u] < 0 || node_region[node_index_v] < 0)
        return false;
      if ((double)kd_tree->getNodeSize(node_index_u) *
            kd_tree->getNodeSize(node_index_v) <=
          min_entries)
        return false;
      const double dist =
        h2opusBBoxDist<double, H2OPUS_HWTYPE_CPU>(kd_tree,
                                                  node_index_u,
                                                  node_index_v);
      const double diam_u =
        h2opusBBoxDiam<double, H2OPUS_HWTYPE_CPU>(kd_tree, node_index_u);
      const double diam_v =
        h2opusBBoxDiam<double, H2OPUS_HWTYPE_CPU>(kd_tree, node_index_v);
      if (diam_u == 0 || diam_v == 0)
        return false;
      return std::max(diam_u, diam_v) <= eta * dist;
    }

  private:
    const double           eta;
    const std::vector<int> node_region;
    const double           min_entries;
  };


  // The P1 basis functions of the far-field coupling split by region: one
  // "piece" per vertex v and user index a of its adjacent interior
  // (material_id != 1) cells, phi_v restricted to those cells.  The coupling
  // matrix of the vertices is K_vw = sum_{a, b} K_(v,a)(w,b), and every piece
  // has a single region, so the region-aware tree applies.  A vertex without
  // interior cells has one empty piece (zero row), like in the vertex cloud.
  template <int dim>
  class VertexPieceCloud : public H2OpusDataSet<double>
  {
  public:
    using cell_iterator =
      typename dealii::Triangulation<dim>::active_cell_iterator;

    VertexPieceCloud(const dealii::Triangulation<dim> &tria);

    size_t
    getDataSetSize() const override
    {
      return piece_vertex.size();
    }

    int
    getDimension() const override
    {
      return dim;
    }

    double
    getDataPoint(size_t point_index, int component) const override
    {
      return vertices[piece_vertex[point_index]][component];
    }

    // vertex index, region (user index) and (cell, local vertex index) list of
    // every piece; pieces are sorted by (vertex, region)
    std::vector<unsigned int>                                       piece_vertex;
    std::vector<int>                                                piece_region;
    std::vector<std::vector<std::pair<cell_iterator, unsigned int>>> piece_cells;

  private:
    const std::vector<dealii::Point<dim>> &vertices;
  };

  // Enlarge the leaf bounding boxes of a piece tree to contain the cells of
  // its pieces, and the parents' boxes to contain their children's.
  template <int dim>
  void
  extend_bounding_boxes_by_piece_cells(
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
    const VertexPieceCloud<dim>              &cloud);

  // Entries of the far-field coupling H2 matrix on vertex pieces: Galerkin
  // basis leaves (integrals of phi_v times the Chebyshev Lagrange polynomials
  // over the piece's cells), dense blocks by quadrature over the non-attached
  // cell pairs (cell-pair kernel values computed once per block), and
  // coupling matrices with the kernel of the region pair.  FunctionGen is
  // VariableFD<dim> (quadrature, kernel).
  template <typename FunctionGen, int dim>
  struct BoxEntryPieceGenerator
    : BoxEntryGen<double, H2OPUS_HWTYPE_CPU, FunctionGen>
  {
  public:
    BoxEntryPieceGenerator(FunctionGen                 &gen,
                           const VertexPieceCloud<dim> &cloud,
                           const std::vector<int>      &node_region);

    virtual void
    basis_leaf(double                                   *leaf,
               int                                       ld,
               TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &kdtree,
               int                                       node_index,
               int                                       slices) override;

    virtual void
    dense_matrix(double                                   *m,
                 int                                       ld,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                 int                                       u_cluster_index,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                 int v_cluster_index) override;

    void
    coupling_matrix(double                                   *coupling,
                    int                                       ld,
                    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                    int                                       u_cluster_index,
                    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                    int                                       v_cluster_index,
                    int                                       slices);

  protected:
    const VertexPieceCloud<dim> &cloud;
    const std::vector<int>      &node_region;
  };



  template <int dim>
  class KernelFEM
  {
  public:
    KernelFEM(const dealii::DoFHandler<dim> &dh);

    virtual double
    operator()(double *pt_x, double *pt_y) const;

    virtual double
    operator()(int ind_x, int ind_y) const;

    std::vector<
      std::set<typename dealii::Triangulation<dim>::active_cell_iterator>> &
    get_vertex_to_cell_map()
    {
      return vertex_to_cell_map;
    }

    std::vector<dealii::types::global_dof_index>
    get_dof_to_vertex_map()
    {
      return dof_to_vertex_map;
    }

    std::vector<dealii::types::global_dof_index>
    get_vertex_to_dof_map()
    {
      return vertex_to_dof_map;
    }

  protected:
    const dealii::DoFHandler<dim> &dh;
    dealii::MappingFE<dim>         mapping;
    std::vector<
      std::set<typename dealii::Triangulation<dim>::active_cell_iterator>>
                                                 vertex_to_cell_map;
    std::vector<dealii::types::global_dof_index> vertex_to_dof_map;
    std::vector<dealii::types::global_dof_index> dof_to_vertex_map;
  };


  template <int dim>
  class HierarchicalMatrix
  {
  public:
    HierarchicalMatrix(const std::shared_ptr<TestParameters<dim>> prm);

    void
    initialize(dealii::DoFHandler<dim>                 &dh,
               PointCloud<dim>                          point_cloud,
               TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kdtree,
               KernelFEM<dim>                          &generator,
               H2OpusBoxCenterAdmissibility            &admissibility,
               const bool print_usage_and_structure = false);
    HMatrix &
    get_hmatrix()
    {
      return hmatrix;
    }

    void
    vmult(dealii::Vector<double> &dst, const dealii::Vector<double> &src) const;

    void
    vmult_add(dealii::Vector<double>       &dst,
              const dealii::Vector<double> &src) const;

  private:
    std::shared_ptr<TestParameters<dim>> prm;

    HMatrix hmatrix;

    std::vector<dealii::types::global_dof_index> vertex_to_dof_map;
    std::vector<dealii::types::global_dof_index> dof_to_vertex_map;

    std::vector<unsigned int> active_vertex_map;
    std::vector<unsigned int> inverse_active_vertex_map;

    std::vector<int> index_map;
    std::vector<int> inverse_index_map;
  };


  template <int dim>
  class QuadraturePointCloud : public H2OpusDataSet<double>
  {
  public:
    QuadraturePointCloud(const dealii::DoFHandler<dim>    &dh,
                         const dealii::FiniteElement<dim> &fe,
                         const dealii::Mapping<dim>       &mapping,
                         const dealii::Quadrature<dim>    &quad);

    ~QuadraturePointCloud() = default;

    size_t
    getDataSetSize() const override
    {
      return n_quad_points;
    }

    int
    getDimension() const override
    {
      return dim;
    }

    virtual double
    getDataPoint(size_t point_index, int component) const override;

    dealii::Vector<double> &
    get_quadrature_weights()
    {
      return quad_weights;
    }

    std::vector<dealii::Point<dim>> &
    get_quadrature_points()
    {
      return quad_points;
    }

    std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator> &
    get_quad_to_cell()
    {
      return quad_to_cell;
    }

    typename dealii::DoFHandler<dim>::active_cell_iterator
    get_cell(unsigned int i)
    {
      return quad_to_cell[i];
    }

    dealii::Point<dim>
    get_point(const unsigned int i)
    {
      return quad_points[i];
    }


  private:
    const dealii::DoFHandler<dim>    &dh;
    const dealii::FiniteElement<dim> &fe;
    const dealii::Mapping<dim>       &mapping;
    const dealii::Quadrature<dim>    &quad;
    unsigned int                      n_quad_points;

    std::vector<dealii::Point<dim>> quad_points;
    dealii::Vector<double>          quad_weights;
    std::vector<typename dealii::DoFHandler<dim>::active_cell_iterator>
      quad_to_cell;
  };

  template <int dim>
  class SharedQuadraturePointCloud : public H2OpusDataSet<double>
  {
  public:
    SharedQuadraturePointCloud(double                     *points_and_weights,
                               const unsigned int          n_quad_points,
                               const unsigned int          quad_size,
                               dealii::Triangulation<dim> &tria);

    ~SharedQuadraturePointCloud() = default;

    size_t
    getDataSetSize() const override
    {
      return n_quad_points;
    }

    int
    getDimension() const override
    {
      return dim;
    }

    double
    get_quadrature_weight(const unsigned int index) const
    {
      return points_and_weights[index * (dim + 1) + dim];
    }

    typename dealii::Triangulation<dim>::active_cell_iterator
    get_cell(const unsigned int index) const
    {
      return cell_map[index / quad_size];
    }

    dealii::Point<dim>
    get_point(const unsigned int i)
    {
      dealii::Point<dim> res;
      for (unsigned int d = 0; d < dim; ++d)
        res[d] = getDataPoint(i, d);
      return res;
    }

    virtual double
    getDataPoint(size_t point_index, int component) const override;

  private:
    double      *points_and_weights;
    unsigned int n_quad_points;
    unsigned int quad_size;
    std::vector<typename dealii::Triangulation<dim>::active_cell_iterator>
      cell_map;
  };

  template <int dim>
  dealii::Vector<double>
  compute_kernel_values_on_quad_points(
    const std::shared_ptr<TestParameters<dim>> prm,
    dealii::DoFHandler<dim>                   &dh,
    dealii::Mapping<dim>                      &mapping,
    dealii::Quadrature<dim>                   &quadrature_formula);


  template <int dim>
  void
  serial_grid_partitioner(dealii::Triangulation<dim> &tria_serial,
                          const MPI_Comm              mpi_comm,
                          const std::shared_ptr<TestParameters<dim>> prm,
                          const unsigned int group_size);
} // namespace H2OpusWrappers
