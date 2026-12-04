#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --job-name=wm_build
#SBATCH --output=%x_%j.log
#
# Build the dependencies of the Whittle-Matern solver into $WM_SW.  Toolchain from
# environment modules (WM_MODULES in env.sh; the names below are those on CU Boulder CURC):
#   gcc/11.2.0, openmpi/4.1.1, mkl/2022.0.2, gsl/2.7, cmake/3.27.7, eigen/3.4.0
# Built from source tarballs placed in $WM_SW/src (versions as in the paper, README Section 2):
#   GoogleTest 1.14, Gmsh SDK 4.12.2 (binary), muParser 2.3.4, p4est 2.8.6,
#   Trilinos 13.4.1 (Epetra stack only), deal.II 9.6.2
# Every step is skipped if its install prefix already exists, so the script
# can be resubmitted after a failure.
set -eo pipefail

WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh                    # loads WM_MODULES, defines WM_SW
module list 2>&1 || true

SW=$WM_SW
SRC=$SW/src
NP=${SLURM_CPUS_PER_TASK:-16}
# compile on node-local disk when it has room, else on scratch
if [ "$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)" -gt 40 ]; then
  B=/tmp/$USER/wm_build
else
  B=/scratch/alpine/$USER/wm_build
fi
mkdir -p $B
echo "build dir: $B   cores: $NP   MKLROOT=$MKLROOT"

# one MKL threading layer (GNU OpenMP) everywhere; threads are set at run time
MKLLIB=$MKLROOT/lib/intel64
MKL_LIBS="$MKLLIB/libmkl_gf_lp64.so;$MKLLIB/libmkl_gnu_thread.so;$MKLLIB/libmkl_core.so;-lgomp;-lpthread;-lm;-ldl"
export CC=mpicc CXX=mpicxx FC=mpif90 F77=mpif77

step() { echo; echo "================ $1  ($(date)) ================"; }

# ---------------------------------------------------------------- GoogleTest
if [ ! -d $SW/gtest-1.14.0 ]; then
  step googletest
  tar xzf $SRC/googletest-1.14.0.tar.gz -C $B
  cmake -S $B/googletest-1.14.0 -B $B/gtest-build -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc \
        -DCMAKE_INSTALL_PREFIX=$SW/gtest-1.14.0
  cmake --build $B/gtest-build -j $NP --target install
fi

# ---------------------------------------------------------------- Gmsh SDK
if [ ! -d $SW/gmsh-4.12.2-Linux64-sdk ]; then
  step gmsh-sdk
  tar xzf $SRC/gmsh-4.12.2-Linux64-sdk.tgz -C $SW
fi
ls $SW/gmsh-4.12.2-Linux64-sdk/lib $SW/gmsh-4.12.2-Linux64-sdk/include

# ---------------------------------------------------------------- muParser
if [ ! -d $SW/muparser-2.3.4 ]; then
  step muparser
  tar xzf $SRC/muparser-2.3.4.tar.gz -C $B
  cmake -S $B/muparser-2.3.4 -B $B/muparser-build -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER=g++ -DCMAKE_C_COMPILER=gcc \
        -DENABLE_OPENMP=OFF -DENABLE_SAMPLES=OFF -DENABLE_WIDE_CHAR=OFF \
        -DCMAKE_INSTALL_PREFIX=$SW/muparser-2.3.4
  cmake --build $B/muparser-build -j $NP --target install
fi

# ---------------------------------------------------------------- p4est
if [ ! -d $SW/p4est-2.8.6 ]; then
  step p4est
  tar xzf $SRC/p4est-2.8.6.tar.gz -C $B
  cd $B/p4est-2.8.6
  ./configure --prefix=$SW/p4est-2.8.6 --enable-mpi --enable-shared \
              --disable-vtk-binary --without-blas \
              CC=mpicc CXX=mpicxx F77=mpif77 FC=mpif90 \
              CFLAGS="-O2 -fPIC" CPPFLAGS="-DSC_LOG_PRIORITY=SC_LP_ESSENTIAL" > $B/p4est-configure.log 2>&1
  make -j $NP > $B/p4est-make.log 2>&1
  make install > $B/p4est-install.log 2>&1
  cd -
fi

# ---------------------------------------------------------------- Trilinos
if [ ! -d $SW/trilinos-13.4.1 ]; then
  step trilinos
  tar xzf $SRC/trilinos-13.4.1.tar.gz -C $B
  cmake -S $B/Trilinos-trilinos-release-13-4-1 -B $B/trilinos-build \
    -DCMAKE_INSTALL_PREFIX=$SW/trilinos-13.4.1 \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DBUILD_SHARED_LIBS=ON \
    -DTPL_ENABLE_MPI=ON \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_Fortran_COMPILER=mpif90 \
    -DCMAKE_CXX_FLAGS="-O2 -fPIC" -DCMAKE_C_FLAGS="-O2 -fPIC" \
    -DTrilinos_ENABLE_ALL_OPTIONAL_PACKAGES=OFF \
    -DTrilinos_ENABLE_Teuchos=ON -DTrilinos_ENABLE_Epetra=ON -DTrilinos_ENABLE_EpetraExt=ON \
    -DTrilinos_ENABLE_AztecOO=ON -DTrilinos_ENABLE_Amesos=ON -DTrilinos_ENABLE_Ifpack=ON \
    -DTrilinos_ENABLE_ML=ON -DTrilinos_ENABLE_Zoltan=ON -DTrilinos_ENABLE_Sacado=ON \
    -DTrilinos_ENABLE_Tpetra=OFF -DTrilinos_ENABLE_Kokkos=OFF -DTrilinos_ENABLE_KokkosKernels=OFF \
    -DTrilinos_ENABLE_MueLu=OFF -DTrilinos_ENABLE_ROL=OFF -DTrilinos_ENABLE_SEACAS=OFF \
    -DTrilinos_ENABLE_TESTS=OFF -DTrilinos_ENABLE_EXAMPLES=OFF \
    -DTrilinos_ENABLE_COMPLEX=OFF \
    -DTPL_BLAS_LIBRARIES="$MKL_LIBS" -DTPL_LAPACK_LIBRARIES="$MKL_LIBS" \
    > $B/trilinos-configure.log 2>&1 || { tail -60 $B/trilinos-configure.log; exit 1; }
  cmake --build $B/trilinos-build -j $NP > $B/trilinos-make.log 2>&1 || { grep -m20 -B5 -A5 "error" $B/trilinos-make.log; exit 1; }
  cmake --install $B/trilinos-build > /dev/null
fi

# ---------------------------------------------------------------- deal.II
if [ ! -d $SW/dealii-9.6.2 ]; then
  step dealii
  tar xzf $SRC/dealii-9.6.2.tar.gz -C $B
  cmake -S $B/dealii-9.6.2 -B $B/dealii-build \
    -DCMAKE_INSTALL_PREFIX=$SW/dealii-9.6.2 \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_Fortran_COMPILER=mpif90 \
    -DDEAL_II_WITH_MPI=ON \
    -DDEAL_II_WITH_P4EST=ON -DP4EST_DIR=$SW/p4est-2.8.6 \
    -DDEAL_II_WITH_TRILINOS=ON -DTRILINOS_DIR=$SW/trilinos-13.4.1 \
    -DDEAL_II_WITH_GSL=ON -DGSL_DIR=$(gsl-config --prefix) \
    -DDEAL_II_WITH_GMSH=ON -DGMSH_DIR=$SW/gmsh-4.12.2-Linux64-sdk \
    -DDEAL_II_WITH_MUPARSER=ON -DMUPARSER_DIR=$SW/muparser-2.3.4 \
    -DDEAL_II_WITH_LAPACK=ON -DLAPACK_FOUND=true -DLAPACK_LIBRARIES="$MKL_LIBS" \
    -DDEAL_II_WITH_PETSC=OFF -DDEAL_II_WITH_SLEPC=OFF -DDEAL_II_WITH_HDF5=OFF \
    -DDEAL_II_WITH_VTK=OFF -DDEAL_II_WITH_ARPACK=OFF -DDEAL_II_WITH_SCALAPACK=OFF \
    -DDEAL_II_WITH_METIS=OFF -DDEAL_II_WITH_SUNDIALS=OFF -DDEAL_II_WITH_ADOLC=OFF \
    -DDEAL_II_WITH_ASSIMP=OFF -DDEAL_II_WITH_CGAL=OFF -DDEAL_II_WITH_GINKGO=OFF \
    -DDEAL_II_WITH_OPENCASCADE=OFF -DDEAL_II_WITH_SYMENGINE=OFF -DDEAL_II_WITH_ARBORX=OFF \
    -DDEAL_II_WITH_TASKFLOW=OFF -DDEAL_II_WITH_TBB=OFF -DDEAL_II_WITH_MAGMA=OFF \
    -DDEAL_II_COMPONENT_EXAMPLES=OFF -DDEAL_II_COMPONENT_DOCUMENTATION=OFF \
    > $B/dealii-configure.log 2>&1 || { tail -80 $B/dealii-configure.log; exit 1; }
  grep -E "DEAL_II_WITH|Configured" $B/dealii-configure.log | head -60
  cmake --build $B/dealii-build -j $NP > $B/dealii-make.log 2>&1 || { grep -m20 -B5 -A5 "error" $B/dealii-make.log; exit 1; }
  cmake --install $B/dealii-build > /dev/null
fi

step done
ls -la $SW
