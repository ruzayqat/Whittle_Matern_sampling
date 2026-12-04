#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=wm_route
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Choose the far-field assembly route of the TLR
# likelihood server for this machine: one outer step and one inner evaluation
# with --assembly=direct (dense A on rank 0) and with --assembly=h2 (TLR(A)
# tile by tile, no dense A), timed, with the peak memory of all ranks.  The
# faster route that fits in the node's memory is written to $WM_RUNS/assembly.txt,
# which the fit, evaluation and sampling scripts read (ASSEMBLY overrides it).
# Usage (from the repository root): sbatch [site flags] cluster_jobs/choose_route_alpine.sh [c8|g9|ma]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal --constraint=64c
# Env: TLR_BINARY (a build with both routes, default solver/build_h2r), ROUTES ("direct h2"), INNER_PER_OUTER (60).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
NP=${SLURM_NTASKS:-64}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}
NCPU=$(( NP * SLURM_CPUS_PER_TASK ))
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_h2r/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
CASE=${1:-c8}
W=$WM_RUNS/route_${CASE}_$SLURM_JOB_ID
mkdir -p $W && cd $W
case $CASE in
  c8) wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
      REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"; REF=subtrop_sea
      OBS="--obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt --normalize=1" ;;
  g9) wm_prm $R/solver/resources/tests/mle_base_era5_G9.prm s.prm
      REG="mountains:1 cold_lowland:2 temperate_lowland:3 warm_lowland:4 great_lakes:5 shelf:6 gulf_carib:7 north_atlantic:8 south_atlantic:9"; REF=south_atlantic
      OBS="--obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt --normalize=1" ;;
  ma) sed "s#set Domain mesh file .*#set Domain mesh file = $R/solver/resources/gmsh/ma_domain_fine.vtk#" \
          $R/solver/resources/tests/mle_base_era5_fine.prm > s.prm
      REG="land:1,3 water:2,4"; REF=water
      OBS="--obs_coords=$R/inverse_problem/mle/data/obs_coords.txt --obs_replicates=$R/inverse_problem/mle/data/obs_replicates.txt" ;;
  *) echo "unknown case $CASE"; exit 1 ;;
esac
SERVER="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --local_duffy=1 --near_xi=3 --near_eta=7 --max_order=0.99 --threads=$NCPU $OBS"
echo "route test ($CASE) on $(hostname): $NP ranks x $SLURM_CPUS_PER_TASK threads, binary $TLR_BINARY"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py route --prm s.prm --work $W --np $NP \
   --regions $REG --ref $REF --server_args "$SERVER" --routes ${ROUTES:-direct h2} \
   --inner_per_outer ${INNER_PER_OUTER:-60} --write $WM_RUNS/assembly.txt
