#include "FractionalVO/inverse_matrix.h"
#include <deal.II/lac/solver_cg.h>

InverseMatrix::InverseMatrix(const dealii::TrilinosWrappers::SparseMatrix &m,
                             const dealii::PreconditionIdentity &preconditioner)
    : matrix(&m), preconditioner(&preconditioner) {}

void InverseMatrix::vmult(
    dealii::TrilinosWrappers::MPI::Vector &dst,
    const dealii::TrilinosWrappers::MPI::Vector &src) const {
  dealii::SolverControl solver_control(src.size(), 1e-8 * src.l2_norm());
  dealii::SolverCG<dealii::TrilinosWrappers::MPI::Vector> solver(
      solver_control);
  dst = 0;
  solver.solve(*matrix, dst, src, *preconditioner);
}
