
#include "FractionalVO/spde_utilities.h"

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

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
      std::vector<dealii::types::global_dof_index> active_dof_index;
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

      H2OpusWrappers::PointCloud<dim> point_cloud(sdh.get_triangulation(),
                                                  n_active_dofs);
      inverse_active_vertex_map = point_cloud.get_inverse_active_vertex_map();
      active_vertex_map         = point_cloud.get_active_vertex_map();

      FullMatrix<double> active_mass_matrix(n_active_dofs, n_active_dofs);
      for (auto entry = mass_matrix.begin(); entry != mass_matrix.end();
           ++entry)
        {
          const auto i = entry->row();
          const auto j = entry->column();
          if (active_dof_index[i] != numbers::invalid_unsigned_int &&
              active_dof_index[j] != numbers::invalid_unsigned_int)
            {
              const auto active_i = inverse_active_vertex_map[i];
              const auto active_j = inverse_active_vertex_map[j];
              active_mass_matrix(active_i, active_j) = entry->value();
            }
        }

      // do the cholesky factorization
      FullMatrix<double> cholesky_copy(n_active_dofs, n_active_dofs);
      active_mass_matrix.cholesky(cholesky_copy);
      cholesky.copy_from(cholesky_copy);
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
      // generate a random vector
      Vector<double> vector(n_active_dofs);

      get_serial_random_vector(vector);
      cholesky.vmult(rhs, vector);
      for (unsigned int i = 0; i < rhs.size(); ++i)
        if (active_vertex_map[i] == numbers::invalid_unsigned_int)
          rhs[i] = 0;
        else
          rhs[i] = vector[active_vertex_map[i]];
    }

    template class RandomVectorGenerator<2>;
  } // namespace spde
} // namespace dealii