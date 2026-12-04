#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=23:00:00
#SBATCH --job-name=wm_rerun
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Re-run of Sections 5.2.2, 5.2.3, 5.3.1 and
# Supplement S2 with the region-aware assembly of the TLR likelihood server
# (direct far field with region-dependent kernels, local-order Duffy rules,
# Gauss orders 4/9).  Usage: sbatch rerun_old_alpine.sh concentric | ma | nested | sampling | mafit
#   concentric: 300 samples on the concentric disks (Section 5.2.2), dense Cholesky of A, figures
#   ma:         300 samples on the land--water domain (Section 5.2.3), figures
#   nested:     Supplement S2: 480 synthetic replicates at the true parameters, fits from three starts
#   sampling:   the three above in one job
#   mafit:      ERA5 fit of the coastal land--water domain (earlier version of the paper), three starts
# Seeds (defaults = the paper's): SEED_CONCENTRIC (20261124), SEED_MA (20261125), SEED_NESTED (20261020).
# Output: $WM_RUNS/rerun_old_<jobid>/<case>/ (OUT_DIR overrides the folder).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_alpine/source/mpi_main_tlr_mle}
R=$WM_REPO
T=$R/solver/resources/tests
DRV=$R/inverse_problem/era5_large/tlr_mle_driver.py
SET=$R/inverse_problem/rerun_old/rerun_setup.py
FIG=$R/inverse_problem/rerun_old/make_rerun_figures.py
BASE=${OUT_DIR:-$WM_RUNS/rerun_old_${SLURM_JOB_ID:-$$}}
mkdir -p $BASE
COMMON="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --local_duffy=1 --near_xi=4 --near_eta=9 --max_order=0.99"
echo "re-run $1 on $(hostname), $(date)"

case_on() { [ "$1" == "sampling" ] || [ "$1" == "$2" ]; }
if case_on "$1" concentric; then
  # ---------------------------------------------------------------- concentric disks (Section 5.2.2)
  W=$BASE/concentric && mkdir -p $W && cd $W
  sed 's/set Number of global refinements = .*/set Number of global refinements = 3/' $T/mpi_concentric_test.prm > s.prm
  python $SET points concentric --out $W
  python -u $DRV sample --prm s.prm --work $W/run --np 16 --regions in:1 out:2 --ref out \
     --server_args "$COMMON --threads=64 --obs_coords=$W/obs_coords.txt --obs_replicates=$W/obs_dummy.txt" \
     --final $W/params.json --n 300 --seed ${SEED_CONCENTRIC:-20261124}
  python -u $FIG concentric --dir $W --out $W/experiment_c || echo "concentric figures failed"
fi
if case_on "$1" ma; then
  # ---------------------------------------------------------------- land--water domain (Section 5.2.3)
  W=$BASE/ma && mkdir -p $W && cd $W
  sed "s#set Domain mesh file .*#set Domain mesh file             = $R/solver/resources/gmsh/ma_domain_fine.vtk#" $T/mpi_ma_test.prm > s.prm
  python $SET points ma --mesh $R/solver/resources/gmsh/ma_domain_fine.vtk --out $W
  python -u $DRV sample --prm s.prm --work $W/run --np 32 --regions land:1,3 water:2,4 --ref water \
     --server_args "$COMMON --threads=64 --obs_coords=$W/obs_coords.txt --obs_replicates=$W/obs_dummy.txt" \
     --final $W/params.json --n 300 --seed ${SEED_MA:-20261125}
  python -u $FIG ma --dir $W --out $W/experiment_a || echo "ma figures failed"
fi
if case_on "$1" nested; then
  # ---------------------------------------------------------------- Supplement S2 (nested disks)
  W=$BASE/nested && mkdir -p $W && cd $W
  cp $T/mle_base_nested.prm s.prm
  python $SET nested --out $W
  NS="$COMMON --threads=64 --obs_coords=$W/obs_coords.txt"
  python -u $DRV sample --prm s.prm --work $W/gen --np 8 --regions core:1 ring:2,3 --ref ring \
     --server_args "$NS --obs_replicates=$W/obs_dummy.txt" --final $W/params.json --n 480 --seed ${SEED_NESTED:-20261020}
  python $SET reps --samples $W/gen/samples.npz --n_raw $(grep -vc "^#" $W/obs_coords.txt) --file $W/obs_replicates_nr480.txt
  # three starts: cold start (land-like defaults) and two perturbed truths
  STARTS=("--start_s 0.701 0.701 --start_kappa 0.13 0.13 --start_rho 0.864 1 --start_eta 0.047"
          "--start_s 0.85 0.58 --start_kappa 0.6 4.5 --start_rho 0.7 1 --start_eta 0.01"
          "--start_s 0.74 0.67 --start_kappa 1.6 2.0 --start_rho 0.35 1 --start_eta 0.05")
  for k in 0 1 2; do
    python -u $DRV fit --prm s.prm --work $W/fit$k --np 8 --regions core:1 ring:2,3 --ref ring \
       --server_args "$NS --obs_replicates=$W/obs_replicates_nr480.txt" ${STARTS[$k]} \
       --s_lo 0.51 --s_hi 0.99 --maxfun 250 --rhobeg 0.08 --rhoend 1e-4 --inner_maxfun 80 --inner_rhoend 1e-5 \
       --polish_maxfun 0 > $W/fit$k.log 2>&1 || echo "nested fit $k failed"
    grep -A3 '"best"' $W/fit$k/mle_result.json | head -5 || true
  done
fi

if [ "$1" == "mafit" ]; then
  # ---------------------------------------------------------------- coastal ERA5 fit (Section 5.3.1, Table 1)
  W=$BASE/mafit && mkdir -p $W && cd $W
  sed "s#set Domain mesh file .*#set Domain mesh file             = $R/solver/resources/gmsh/ma_domain_fine.vtk#" $T/mle_base_era5_fine.prm > s.prm
  D=$R/inverse_problem/mle/data
  MS="$COMMON --threads=20 --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates.txt"
  # Table 1 estimates of the old code as the first start, two perturbed starts
  STARTS=("--start_s 0.701 0.796 --start_kappa 0.130 0.246 --start_rho 0.864 1 --start_eta 0.047"
          "--start_s 0.62 0.88 --start_kappa 0.05 0.5 --start_rho 1.2 1 --start_eta 0.02"
          "--start_s 0.80 0.70 --start_kappa 0.3 0.1 --start_rho 0.6 1 --start_eta 0.1")
  for k in 0 1 2; do
    ( python -u $DRV fit --prm s.prm --work $W/fit$k --np 8 --regions land:1,3 water:2,4 --ref water \
        --server_args "$MS" ${STARTS[$k]} --s_lo 0.51 --s_hi 0.99 --maxfun 200 --rhobeg 0.08 --rhoend 1e-4 \
        --inner_maxfun 80 --inner_rhoend 1e-5 --polish_maxfun 0 > $W/fit$k.log 2>&1 || echo "ma fit $k failed" ) &
    sleep 20
  done
  wait
  for k in 0 1 2; do python - <<PYEOF
import json
b = json.load(open("$W/fit$k/mle_result.json"))["best"]
print("start $k:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in b.items() if k not in ("outer", "kind")})
PYEOF
  done
fi
echo "done $(date)"
