// ---------------------------------------------------------------------
// (Duffy-type) transformations for linear elements defined on triangles.
//
// Wenyu Lei
// Jan 5, 2023
// ---------------------------------------------------------------------

#pragma once

#include <deal.II/base/exceptions.h>
#include <deal.II/base/point.h>

#include <vector>

/**
 * @brief Boundary element transformation base class.
 *
 * It requires a virtual evaluation to compute the values of \phi_j(x) -
 * \phi_j(y) for all local shape functions \phi_j at the point
 * (1,\eta_1,\eta_2,\eta_3)\in [0,1]^4. Note the the number of local shape
 * functions depends of the attaching relations between two cells. We also note
 * that we have set $\xi = 1$, namely the target values has been rescaled by
 * \xi^2 and this factor is implemented into the local assembling part. So the
 * input argument for the evaluation is a vector of 3d points for \eta only.
 */
template <int dim>
class BE_IntegrationBase
{
public:
  BE_IntegrationBase(const unsigned int n_basis);

  BE_IntegrationBase(BE_IntegrationBase<dim> &&) = default;

  BE_IntegrationBase(const BE_IntegrationBase<dim> &) = default;

  virtual ~BE_IntegrationBase() = default;

  // The return value here is 1. The jacobian value, i.e. \eta_2, is implemented
  // into the assembling part.
  virtual double
  evaluate(const dealii::Point<dim> &unit_point,
           std::vector<double>      &values) const = 0;

  unsigned int
  n() const;

  virtual std::unique_ptr<BE_IntegrationBase<dim>>
  clone() const = 0;

private:
  const unsigned int n_basis;
};

template <int dim>
inline unsigned int
BE_IntegrationBase<dim>::n() const
{
  return n_basis;
}

/**
 * @brief Evaluation class for the vertex-sharing case. The subroutine
 * get_pair returns the points in the reference cells for cell_i and cell_j when
 * \xi = 1.
 */
class BE_Vertex1 : public BE_IntegrationBase<3>
{
public:
  BE_Vertex1();

  ~BE_Vertex1() = default;

  // The return value is the jacobian of the transformation with \xi=1. The \xi
  // part is implemented into the assembling part.
  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Vertex2 : public BE_IntegrationBase<3>
{
public:
  BE_Vertex2();

  ~BE_Vertex2() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

/**
 * @brief Evaluation class for the edge-sharing case. The subroutine
 * get_pair returns the points in the reference cells for cell_i and cell_j when
 * \xi = 1.
 */
class BE_Edge1 : public BE_IntegrationBase<3>
{
public:
  BE_Edge1();

  ~BE_Edge1() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Edge2 : public BE_IntegrationBase<3>
{
public:
  BE_Edge2();

  ~BE_Edge2() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Edge3 : public BE_IntegrationBase<3>
{
public:
  BE_Edge3();

  ~BE_Edge3() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Edge4 : public BE_IntegrationBase<3>
{
public:
  BE_Edge4();

  ~BE_Edge4() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Edge5 : public BE_IntegrationBase<3>
{
public:
  BE_Edge5();

  ~BE_Edge5() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

/**
 * @brief Evaluation class for the identical case.
 */
class BE_Cell1 : public BE_IntegrationBase<3>
{
public:
  BE_Cell1();

  ~BE_Cell1() = default;

  // The return value here is 1. The jacobian value is absorbed
  // into the assembling part.
  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  /**
   * @brief Return the rescaled point in the denominator in the kernel,
   * i.e. x-y and rescaled by \xi
   */
  dealii::Point<2>
  get_point(const dealii::Point<3> &p) const;

  /**
   * @brief returns the points and their derivative w.r.t \eta_1
   * in the reference cells for cell_i (TODO: remove the derivative part due to
   * the old method)
   */
  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair_x(const dealii::Point<3> &p) const;

  /**
   * @brief returns the points and their derivative w.r.t \eta_1
   * in the reference cells for cell_j (TODO: remove the derivative part due to
   * the old method)
   */
  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair_y(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Cell2 : public BE_IntegrationBase<3>
{
public:
  BE_Cell2();

  ~BE_Cell2() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  dealii::Point<2>
  get_point(const dealii::Point<3> &p) const;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair_x(const dealii::Point<3> &p) const;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair_y(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};

class BE_Cell3 : public BE_IntegrationBase<3>
{
public:
  BE_Cell3();

  ~BE_Cell3() = default;

  virtual double
  evaluate(const dealii::Point<3> &unit_point,
           std::vector<double>    &values) const override;

  dealii::Point<2>
  get_point(const dealii::Point<3> &p) const;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair_x(const dealii::Point<3> &p) const;

  std::pair<dealii::Point<2>, dealii::Point<2>>
  get_pair_y(const dealii::Point<3> &p) const;

  virtual std::unique_ptr<BE_IntegrationBase<3>>
  clone() const override;
};
