

#include "FractionalVO/be_integration.h"

using namespace dealii;

template <int dim>
BE_IntegrationBase<dim>::BE_IntegrationBase(const unsigned int n_basis)
  : n_basis(n_basis)
{}


BE_Vertex1::BE_Vertex1()
  : BE_IntegrationBase<3>(5)
{}

double
BE_Vertex1::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 5);
  AssertDimension(this->n(), 5);

  values[0] = p[1] - 1;
  values[1] = 1 - p[0];
  values[2] = p[0];
  values[3] = -p[1] * (1 - p[2]);
  values[4] = -p[1] * p[2];

  return 1;
}

std::pair<Point<2>, Point<2>>
BE_Vertex1::get_pair(const Point<3> &p) const
{
  Point<2> first(1.0, p[0]);
  Point<2> second(p[1], p[1] * p[2]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Vertex1::clone() const
{
  return std::make_unique<BE_Vertex1>(*this);
}

BE_Vertex2::BE_Vertex2()
  : BE_IntegrationBase<3>(5)
{}

double
BE_Vertex2::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 5);
  AssertDimension(this->n(), 5);

  values[0] = 1 - p[1];
  values[1] = p[1] * (1 - p[2]);
  values[2] = p[1] * p[2];
  values[3] = p[0] - 1;
  values[4] = -p[0];

  return 1;
}

std::pair<Point<2>, Point<2>>
BE_Vertex2::get_pair(const Point<3> &p) const
{
  Point<2> first(p[1], p[1] * p[2]);
  Point<2> second(1.0, p[0]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Vertex2::clone() const
{
  return std::make_unique<BE_Vertex2>(*this);
}


BE_Edge1::BE_Edge1()
  : BE_IntegrationBase<3>(4)
{}

double
BE_Edge1::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 4);
  AssertDimension(this->n(), 4);

  values[0] = -p[0] * p[1];
  values[1] = p[0] * (1 - p[2]);
  values[2] = p[0] * p[2];
  values[3] = -p[0] * (1 - p[1]);
  return p[0] * p[0];
}

std::pair<Point<2>, Point<2>>
BE_Edge1::get_pair(const Point<3> &p) const
{
  Point<2> first(1.0, p[0] * p[2]);
  Point<2> second(1 - p[0] * p[1], p[0] * (1 - p[1]));
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Edge1::clone() const
{
  return std::make_unique<BE_Edge1>(*this);
}


BE_Edge2::BE_Edge2()
  : BE_IntegrationBase<3>(4)
{}

double
BE_Edge2::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 4);
  AssertDimension(this->n(), 4);

  values[0] = -p[0] * p[1] * p[2];
  values[1] = -p[0] * (1 - p[1]);
  values[2] = p[0];
  values[3] = -p[0] * p[1] * (1 - p[2]);
  return p[0] * p[0] * p[1];
}

std::pair<Point<2>, Point<2>>
BE_Edge2::get_pair(const Point<3> &p) const
{
  Point<2> first(1.0, p[0]);
  Point<2> second(1 - p[0] * p[1] * p[2], p[0] * p[1] * (1 - p[2]));
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Edge2::clone() const
{
  return std::make_unique<BE_Edge2>(*this);
}


BE_Edge3::BE_Edge3()
  : BE_IntegrationBase<3>(4)
{}

double
BE_Edge3::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 4);
  AssertDimension(this->n(), 4);

  values[0] = p[0] * p[1];
  values[1] = -p[0] * (1 - p[1] * p[2]);
  values[2] = p[0] * (1 - p[1]);
  values[3] = -p[0] * p[1] * p[2];
  return p[0] * p[0] * p[1];
}

std::pair<Point<2>, Point<2>>
BE_Edge3::get_pair(const Point<3> &p) const
{
  Point<2> first(1.0 - p[0] * p[1], p[0] * (1 - p[1]));
  Point<2> second(1, p[0] * p[1] * p[2]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Edge3::clone() const
{
  return std::make_unique<BE_Edge3>(*this);
}


BE_Edge4::BE_Edge4()
  : BE_IntegrationBase<3>(4)
{}

double
BE_Edge4::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 4);
  AssertDimension(this->n(), 4);

  values[0] = p[0] * p[1] * p[2];
  values[1] = p[0] * (1 - p[1]);
  values[2] = p[0] * p[1] * (1 - p[2]);
  values[3] = -p[0];
  return p[0] * p[0] * p[1];
}

std::pair<Point<2>, Point<2>>
BE_Edge4::get_pair(const Point<3> &p) const
{
  Point<2> first(1.0 - p[0] * p[1] * p[2], p[0] * p[1] * (1 - p[2]));
  Point<2> second(1, p[0]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Edge4::clone() const
{
  return std::make_unique<BE_Edge4>(*this);
}


BE_Edge5::BE_Edge5()
  : BE_IntegrationBase<3>(4)
{}

double
BE_Edge5::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 4);
  AssertDimension(this->n(), 4);

  values[0] = p[0] * p[1] * p[2];
  values[1] = -p[0] * (1 - p[1]);
  values[2] = p[0] * (1 - p[1] * p[2]);
  values[3] = -p[0] * p[1];
  return p[0] * p[0] * p[1];
}

std::pair<Point<2>, Point<2>>
BE_Edge5::get_pair(const Point<3> &p) const
{
  Point<2> first(1.0 - p[0] * p[1] * p[2], p[0] * (1 - p[1] * p[2]));
  Point<2> second(1, p[0] * p[1]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Edge5::clone() const
{
  return std::make_unique<BE_Edge5>(*this);
}


BE_Cell1::BE_Cell1()
  : BE_IntegrationBase<3>(3)
{}

double
BE_Cell1::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 3);
  AssertDimension(this->n(), 3);

  values[0] = -p[2];
  values[1] = -(1 - p[2]);
  values[2] = 1.0;
  return 1.0;
}

Point<2>
BE_Cell1::get_point(const Point<3> &p) const
{
  return Point<2>(p[2], 1.0);
}

std::pair<Point<2>, Point<2>>
BE_Cell1::get_pair_x(const Point<3> &p) const
{
  Point<2> first(1.0, 1 - p[0] + p[0] * p[1]);
  Point<2> second(0, p[0]);
  return std::make_pair(first, second);
}

std::pair<Point<2>, Point<2>>
BE_Cell1::get_pair_y(const Point<3> &p) const
{
  Point<2> first(1 - p[0] * p[1] * p[2], 1 - p[0]);
  Point<2> second(-p[0] * p[2], 0);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Cell1::clone() const
{
  return std::make_unique<BE_Cell1>(*this);
}


BE_Cell2::BE_Cell2()
  : BE_IntegrationBase<3>(3)
{}

double
BE_Cell2::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 3);
  AssertDimension(this->n(), 3);

  values[0] = -1.0;
  values[1] = 1 - p[2];
  values[2] = p[2];
  return 1.0;
}

Point<2>
BE_Cell2::get_point(const Point<3> &p) const
{
  return Point<2>(1.0, p[2]);
}

std::pair<Point<2>, Point<2>>
BE_Cell2::get_pair_x(const Point<3> &p) const
{
  Point<2> first(1.0, p[0] - p[0] * p[1] + p[0] * p[1] * p[2]);
  Point<2> second(0, -p[0] + p[0] * p[2]);
  return std::make_pair(first, second);
}

std::pair<Point<2>, Point<2>>
BE_Cell2::get_pair_y(const Point<3> &p) const
{
  Point<2> first(1 - p[0] * p[1], p[0] - p[0] * p[1]);
  Point<2> second(-p[0], -p[0]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Cell2::clone() const
{
  return std::make_unique<BE_Cell2>(*this);
}



BE_Cell3::BE_Cell3()
  : BE_IntegrationBase<3>(3)
{}

double
BE_Cell3::evaluate(const Point<3> &p, std::vector<double> &values) const
{
  AssertDimension(values.size(), 3);
  AssertDimension(this->n(), 3);

  values[0] = p[2];
  values[1] = -1.0;
  values[2] = 1 - p[2];
  return 1.0;
}

Point<2>
BE_Cell3::get_point(const Point<3> &p) const
{
  return Point<2>(p[2], p[2] - 1);
}

std::pair<Point<2>, Point<2>>
BE_Cell3::get_pair_x(const Point<3> &p) const
{
  Point<2> first(1 - p[0] * p[1] * p[2], p[0] - p[0] * p[1] * p[2]);
  Point<2> second(-p[0] * p[2], -p[0] * p[2]);
  return std::make_pair(first, second);
}

std::pair<Point<2>, Point<2>>
BE_Cell3::get_pair_y(const Point<3> &p) const
{
  Point<2> first(1., p[0] - p[0] * p[1]);
  Point<2> second(0, -p[0]);
  return std::make_pair(first, second);
}

std::unique_ptr<BE_IntegrationBase<3>>
BE_Cell3::clone() const
{
  return std::make_unique<BE_Cell3>(*this);
}

template class BE_IntegrationBase<1>;
// template class BE_IntegrationBase<2>;
template class BE_IntegrationBase<3>;
