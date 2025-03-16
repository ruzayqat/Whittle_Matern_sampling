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

      bool
      is_initialized() const
      {
        return n_active_dofs > 0;
      }

    private:
      std::default_random_engine       generator;
      std::normal_distribution<double> distribution;

      dealii::FullMatrix<double>                   cholesky;
      std::vector<dealii::types::global_dof_index> active_dof_index;
      unsigned int                                 n_active_dofs;
    };
  } // namespace spde
} // namespace dealii