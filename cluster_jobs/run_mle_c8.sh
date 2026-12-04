#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=3
#SBATCH --mem=420G
#SBATCH --time=7-00:00:00
#SBATCH --job-name=wm_mle8
#SBATCH --output=%x_%j.log
#
# Nested maximum-likelihood estimation on ERA5 domain B with the data-driven
# scheme c8: 4 land + 4 water regions from k-means on the 1979-2022 monthly
# record (regions_cluster.py, relabel_mesh.py); (s, kappa, mu) per region and
# the relative nugget, 25 parameters (the overall scale is profiled).  Data:
# July means 1979-2024 with the per-location mean profiled out (45 Helmert
# contrasts, make_anomaly_data.py).  s_r in [0.51, 0.99] (inside (1/2, 1)):
# the near-field Duffy rules use the local order of each element pair
# (--local_duffy=1), which keeps them accurate for orders close to 1; Gauss
# orders xi 4 / eta 9 (bench_duffy2: log det A within 1.6 of the xi 8 / eta
# 14 reference at the starting point).
# TLR likelihood (Section 4, Algorithm 1), own TLR Cholesky, tabulated kernels.
# Usage: sbatch [--nodelist=...] run_mle_c8.sh <tag>
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
D=${DATA_DIR:-$WM_DATA/era5_B}
TAG=${1:-r0}
W=$WM_RUNS/mle_c8_$TAG
mkdir -p $W && cd $W
NP=${NP:-32}
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
RHO=$(python -c "import json; m=json.load(open('$D/obs_helmert_meta.json'))['regions']; print(' '.join('%.4f' % m[k]['rho_start'] for k in ['cold_land','highplains','midlat_land','subtrop_land','lakes_stl','shelf','subtrop_sea','tropical']))")
echo "start rho: $RHO"
EPS=${EPS:-1e-10}
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --near=table --local_duffy=1 --near_xi=${NEAR_XI:-4} --near_eta=${NEAR_ETA:-9} --threads=96 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_helmert.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py fit --prm c8.prm --work $W --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" \
   --start_s 0.701 0.701 0.701 0.701 0.796 0.796 0.796 0.796 \
   --start_kappa 0.130 0.130 0.130 0.130 0.246 0.246 0.246 0.246 \
   --start_rho $RHO --start_eta 0.047 --s_lo ${S_LO:-0.51} --s_hi ${S_HI:-0.99} \
   --maxfun ${MAXFUN:-420} --rhobeg ${RHOBEG:-0.08} --rhoend ${RHOEND:-1e-3} --inner_maxfun ${INNER_MAXFUN:-90}
