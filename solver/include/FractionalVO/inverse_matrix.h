#ifndef INVERSE_MATRIX_H
#define INVERSE_MATRIX_H

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

class InverseMatrix {
public:
  InverseMatrix(const dealii::TrilinosWrappers::SparseMatrix &m,
                const dealii::PreconditionIdentity &preconditioner);

  void vmult(dealii::TrilinosWrappers::MPI::Vector &dst,
             const dealii::TrilinosWrappers::MPI::Vector &src) const;

private:
  const dealii::SmartPointer<const dealii::TrilinosWrappers::SparseMatrix>
      matrix;
  const dealii::SmartPointer<const dealii::PreconditionIdentity> preconditioner;
};

#endif
