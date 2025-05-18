#include "FractionalVO/spde_utilities.h"

#include <deal.II/base/index_set.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/generic_linear_algebra.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/meshworker/copy_data.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/meshworker/scratch_data.h>

#include "FractionalVO/h2opus_wrappers.h"

namespace dealii
{
  namespace spde
  {
    template <int dim>
    RandomVectorGenerator<dim>::RandomVectorGenerator(const double mean,
                                                      const double stddev)
      : generator()
      , distribution(mean, stddev)
    {}

    template <int dim>
    void
    RandomVectorGenerator<dim>::initialize(const DoFHandler<dim> &sdh,
                                           const Mapping<dim>    &mapping)
    {
      // Assemble the global matrix
      std::cout << "   Assembling the mass ...\n";
      SparseMatrix<double>      mass_matrix;
      AffineConstraints<double> constraints;
      SparsityPattern           sp;
      const auto               &fe = sdh.get_fe();

      constraints.clear();
      DoFTools::make_hanging_node_constraints(sdh, constraints);
      constraints.close();
      DynamicSparsityPattern dsp(sdh.n_dofs());
      DoFTools::make_sparsity_pattern(sdh, dsp, constraints, false);
      sp.copy_from(dsp);
      mass_matrix.reinit(sp);

      QGauss<dim>        quadrature_formula(1);
      FEValues<dim>      fe_values(mapping,
                              fe,
                              quadrature_formula,
                              update_values | update_JxW_values);
      unsigned int       n_dofs_per_cell = sdh.get_fe().dofs_per_cell;
      FullMatrix<double> local_mass(n_dofs_per_cell, n_dofs_per_cell);
      std::vector<types::global_dof_index> local_indices(n_dofs_per_cell);

      mass_matrix = 0;
      for (auto &cell : sdh.active_cell_iterators())
        {
          fe_values.reinit(cell);
          cell->get_dof_indices(local_indices);
          local_mass = 0;

          for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
            {
              const double JxW = fe_values.JxW(q);
              for (unsigned int i = 0; i < n_dofs_per_cell; ++i)
                {
                  const double u = fe_values.shape_value(i, q);
                  for (unsigned int j = 0; j < n_dofs_per_cell; ++j)
                    {
                      const double v = fe_values.shape_value(j, q);
                      local_mass(i, j) += u * v * JxW;
                    }
                }
            }
          constraints.distribute_local_to_global(local_mass,
                                                 local_indices,
                                                 mass_matrix);
        }


      // extract the matrix matrix for the active points
      std::cout << "   Extracting the active mass...\n";
      active_dof_index.resize(sdh.n_dofs());
      std::vector<types::global_dof_index> face_local_indices(fe.dofs_per_face);
      for (unsigned int i = 0; i < sdh.n_dofs(); ++i)
        active_dof_index[i] = 0;

      for (const auto &cell : sdh.active_cell_iterators())
        {
          cell->get_dof_indices(local_indices);
          if (cell->material_id() == 1)
            {
              for (unsigned int v = 0; v < fe.dofs_per_cell; ++v)
                active_dof_index[local_indices[v]] =
                  numbers::invalid_unsigned_int;
            }
          if (cell->at_boundary())
            {
              for (unsigned int f = 0; f < dim + 1; ++f)
                {
                  if (cell->face(f)->at_boundary())
                    {
                      cell->face(f)->get_dof_indices(face_local_indices);
                      for (unsigned int i = 0; i < fe.dofs_per_face; ++i)
                        active_dof_index[face_local_indices[i]] =
                          numbers::invalid_unsigned_int;
                    }
                }
            }
        }
      n_active_dofs = 0;
      for (unsigned int i = 0; i < sdh.n_dofs(); ++i)
        if (active_dof_index[i] != numbers::invalid_unsigned_int)
          {
            active_dof_index[i] = n_active_dofs;
            n_active_dofs++;
          }

      FullMatrix<double> active_mass_matrix(n_active_dofs, n_active_dofs);
      for (auto entry = mass_matrix.begin(); entry != mass_matrix.end();
           ++entry)
        {
          const auto i = entry->row();
          const auto j = entry->column();
          if (active_dof_index[i] != numbers::invalid_unsigned_int &&
              active_dof_index[j] != numbers::invalid_unsigned_int)
            {
              const auto active_i                    = active_dof_index[i];
              const auto active_j                    = active_dof_index[j];
              active_mass_matrix(active_i, active_j) = entry->value();
            }
        }
      std::cout << " Matrix norm: " << active_mass_matrix.frobenius_norm()
                << std::endl;
      // do the cholesky factorization
      std::cout << "   Doing Cholesky factorization ...\n";
      cholesky.cholesky(active_mass_matrix);
    }

    template <int dim>
    void
    RandomVectorGenerator<dim>::get_serial_random_vector(Vector<double> &vector)
    {
      // generate a random vector
      for (unsigned int i = 0; i < vector.size(); ++i)
        vector[i] = distribution(generator);
    }

    template <int dim>
    void
    RandomVectorGenerator<dim>::get_serial_random_rhs(Vector<double> &rhs)
    {
      Vector<double> vector(n_active_dofs);

      get_serial_random_vector(vector);
      Vector<double> temp(n_active_dofs);
      cholesky.vmult(temp, vector);
      for (unsigned int i = 0; i < rhs.size(); ++i)
        if (active_dof_index[i] == numbers::invalid_unsigned_int)
          rhs[i] = 0;
        else
          rhs[i] = temp[active_dof_index[i]];
    }

    template <int dim>
    DistributedRandomVectorGenerator<dim>::DistributedRandomVectorGenerator(
      const MPI_Comm &mpi_communicator,
      const double    mean,
      const double    stddev)
      : mpi_communicator(mpi_communicator)
      , base_seed(42 + 123456789 *
                         Utilities::MPI::this_mpi_process(mpi_communicator))
      , generator(base_seed)
      , distribution(mean, stddev)
    {
      // Generate a cholesky factorization of the mass matrix only the
      // reference element.
      double cholesky_array[(dim + 1) * (dim + 1)] = {0.288675134594813,
                                                      0,
                                                      0,
                                                      0.144337567297406,
                                                      0.250000000000000,
                                                      0,
                                                      0.144337567297406,
                                                      0.083333333333333,
                                                      0.235702260395516};
      FullMatrix<double> matrix_copy(dim + 1, dim + 1, cholesky_array);
      reference_cholesky.copy_from(matrix_copy);
    }

    template <int dim>
    void
    DistributedRandomVectorGenerator<dim>::get_distributed_random_rhs(
      const DoFHandler<dim>                                     &dh,
      const parallel::fullydistributed::Triangulation<dim, dim> &tria,
      const AffineConstraints<double>                           &constraints,
      TrilinosWrappers::MPI::Vector                             &rhs)
    {
      // We collect some basic infomation from each process.
      const unsigned int n_owned_active_cells =
        tria.n_locally_owned_active_cells();
      const unsigned int n_global_active_cells = tria.n_global_active_cells();
      const unsigned int local_size = n_owned_active_cells * (dim + 1);


      const unsigned int n_process =
        Utilities::MPI::n_mpi_processes(mpi_communicator);
      const unsigned int rank =
        Utilities::MPI::this_mpi_process(mpi_communicator);

      std::vector<unsigned int> local_size_in_process(n_process);
      local_size_in_process =
        Utilities::MPI::gather(mpi_communicator, local_size);

      std::vector<double> random_vector(local_size);
      // Now we create a long random vector in process 0 and split it into each
      // process
      if (rank == 0)
        {
          std::vector<unsigned int> range_vector(n_process + 1);
          range_vector[0]    = 0;
          unsigned int count = 0;
          for (unsigned int r = 0; r < n_process; ++r)
            {
              count += local_size_in_process[r];
              range_vector[r + 1] = count;
            }

          std::vector<double> global_random_vector(n_global_active_cells *
                                                   (dim + 1));
          for (unsigned int i = 0; i < global_random_vector.size(); ++i)
            {
              global_random_vector[i] = get_random_number();
            }
          for (unsigned int i = 0; i < local_size; ++i)
            {
              random_vector[i] = global_random_vector[i]; // Example data
            }
          // Send the second half (indices 50-99) to process 1
          for (unsigned int r = 1; r < n_process; ++r)
            {
              MPI_Send(global_random_vector.data() +
                         range_vector[r],        // Address of the second half
                       local_size_in_process[r], // Number of elements (50)
                       MPI_DOUBLE,               // Data type
                       r,                        // Destination rank (process 1)
                       0,                        // Message tag
                       MPI_COMM_WORLD);
            }
        }
      else
        {
          // Receive the second half from process 0
          MPI_Recv(random_vector.data(), // Buffer to store received data
                   local_size,           // Expected number of elements (50)
                   MPI_DOUBLE,           // Data type
                   0,                    // Source rank (process 0)
                   0,                    // Message tag
                   MPI_COMM_WORLD,
                   MPI_STATUS_IGNORE); // Optional status
        }
      // Now we are ready to create the rhs vector

      rhs = 0;

      const unsigned int n_dofs = dh.get_fe().n_dofs_per_cell();
      std::vector<types::global_dof_index> local_indices(n_dofs);
      Vector<double>                       local_random_vector(n_dofs);
      Vector<double>                       local_rhs(n_dofs);

      unsigned int number_count = 0;

      for (const auto &cell : dh.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(local_indices);
            local_random_vector = 0;
            local_rhs           = 0;

            for (unsigned int i = 0; i < n_dofs; ++i)
              if (constraints.is_constrained(local_indices[i]))
                local_random_vector[i] = 0;
              else
                {
                  local_random_vector[i] = random_vector[number_count++];
                }

            FullMatrix<double> local_cholesky(n_dofs, n_dofs);
            local_cholesky.copy_from(reference_cholesky);
            local_cholesky *= sqrt(2 * cell->measure());
            local_cholesky.vmult(local_rhs, local_random_vector);
            constraints.distribute_local_to_global(local_rhs,
                                                   local_indices,
                                                   rhs);
          }
      rhs.compress(VectorOperation::add);
    }



    template class RandomVectorGenerator<2>;
    template class RandomVectorGenerator<3>;
    template class DistributedRandomVectorGenerator<2>;
    template class DistributedRandomVectorGenerator<3>;
  } // namespace spde
} // namespace dealii
