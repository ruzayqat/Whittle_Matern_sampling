#!/bin/bash -l
# Python environment of the ERA5 preprocessing, the mesh generation and the MLE driver.
# Creates $PYENV (default $WM_SW/pyenv, see env.sh).  Run it once on a login or compile node:
#   bash cluster_jobs/setup_pyenv.sh            (from the repository root, or with WM_REPO set)
# WM_PYTHON_MODULE names the Python module to load (default python/3.10.2, as on CU Boulder CURC);
# without environment modules, python3 from PATH is used.
set -eo pipefail
WM_REPO=${WM_REPO:-$PWD}
export WM_MODULES=""                       # env.sh: paths only, the Python module is loaded below
source $WM_REPO/cluster_jobs/env.sh
if command -v module >/dev/null 2>&1; then
  module purge
  module load ${WM_PYTHON_MODULE:-python/3.10.2} || echo "module ${WM_PYTHON_MODULE:-python/3.10.2} not found; using $(command -v python3)"
fi
PY=$PYENV
if [ ! -x $PY/bin/python ]; then
  python3 -m venv $PY
fi
source $PY/bin/activate
pip install --upgrade pip wheel > /dev/null
pip install numpy scipy matplotlib xarray netCDF4 h5netcdf gmsh Py-BOBYQA pyyaml
python -c "import numpy, scipy, xarray, netCDF4, gmsh, pybobyqa; print('pyenv OK', numpy.__version__, scipy.__version__, xarray.__version__, gmsh.__version__, pybobyqa.__version__)"
