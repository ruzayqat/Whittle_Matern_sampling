#pragma once

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/full_matrix.h>

#include <random>

namespace dealii
{
  namespace spde
  {
    template <int dim>
    class RandomVectorGenerator
    {
    public:
      RandomVectorGenerator(const double mean = 0.0, const double stddev = 1.0);

      void
      initialize(const dealii::DoFHandler<dim> &sdh,
                 const Mapping<dim>            &mapping);

      void
      get_serial_random_vector(Vector<double> &vector);

      void
      get_serial_random_rhs(Vector<double> &rhs);

    private:
      std::default_random_engine       generator;
      std::normal_distribution<double> distribution;

      dealii::FullMatrix<double> cholesky;
      std::vector<unsigned int>  active_vertex_map;
      std::vector<unsigned int>  inverse_active_vertex_map;
      unsigned int               n_active_dofs;
    };
  } // namespace spde
} // namespace dealii