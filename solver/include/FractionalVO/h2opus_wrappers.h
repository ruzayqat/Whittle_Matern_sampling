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
    BoxEntrySharedQuadGenerator(FunctionGen &gen);

    virtual void
    dense_matrix(double                                   *m,
                 int                                       ld,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &u_kdtree,
                 int                                       u_cluster_index,
                 TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> &v_kdtree,
                 int v_cluster_index) override;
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
