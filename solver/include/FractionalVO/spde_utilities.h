#pragma once

#include <deal.II/base/mpi.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/generic_linear_algebra.h>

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

      std::mt19937 &
      get_generator()
      {
        return generator;
      }

      std::normal_distribution<double> &
      get_distribution()
      {
        return distribution;
      }


      bool
      is_initialized() const
      {
        return n_active_dofs > 0;
      }

    private:
      std::mt19937                     generator;
      std::normal_distribution<double> distribution;

      dealii::FullMatrix<double>                   cholesky;
      std::vector<dealii::types::global_dof_index> active_dof_index;
      unsigned int                                 n_active_dofs;
    };

    template <int dim>
    class DistributedRandomVectorGenerator
    {
    public:
      DistributedRandomVectorGenerator(const MPI_Comm &mpi_communicator,
                                       const double    mean   = 0.0,
                                       const double    stddev = 1.0);

      // void
      // get_distributed_random_vector(
      //   const dealii::DoFHandler<dim>         &dh,
      //   const Mapping<dim>                    &mapping,
      //   const AffineConstraints<double>       &constraints,
      //   dealii::TrilinosWrappers::MPI::Vector &vector);

      void
      get_distributed_random_rhs(
        const DoFHandler<dim>                                     &dh,
        const parallel::fullydistributed::Triangulation<dim, dim> &tria,
        const AffineConstraints<double>                           &constraints,
        TrilinosWrappers::MPI::Vector                             &rhs);

      double
      get_random_number()
      {
        return distribution(generator);
      }

      void
      discard_in_generator(unsigned int num)
      {
        generator.discard(num);
      }

      void
      reseed(unsigned int seed)
      {
        generator.seed(seed);
      }


    private:
      const MPI_Comm                   mpi_communicator;
      unsigned int                     base_seed;
      std::default_random_engine       generator;
      std::normal_distribution<double> distribution;
      dealii::FullMatrix<double>       reference_cholesky;
    };
  } // namespace spde
} // namespace dealii