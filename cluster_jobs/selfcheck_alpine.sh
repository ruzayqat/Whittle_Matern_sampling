#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_selfchk
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Consistency check of the sampler with the
# likelihood: 45 model samples y = u/mu_r + sigma_o eps (samples.npz of a
# sample_alpine.sh run) are used as data, and the inner search (scale ratios,
# nugget) is run at the fitted theta_s from the fitted (rho, eta).  If the
# samples follow the fitted model, the re-estimated mu_r, eta stay at the fit.
# Usage: sbatch selfcheck_alpine.sh c8|g9 <sample run dir> <final_point.json>
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=2
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_alpine/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
SCHEME=$1
SD=$2
FINAL=$3
W=$WM_RUNS/selfcheck_${SCHEME}_$SLURM_JOB_ID
mkdir -p $W && cd $W
python - <<PYEOF
import numpy as np
S = np.load("$SD/samples.npz", allow_pickle=True)
n_raw = sum(1 for l in open("$D/obs_coords.txt") if l.strip() and not l.startswith("#"))
Y = np.zeros((n_raw, 45))
Y[S["rows"]] = S["y"][:, 45:90]   # samples 46..90 (not the ones on the maps)
np.savetxt("$W/model_reps.txt", Y, fmt="%.7e")
print("model replicates", Y.shape, "SD", Y.std())
PYEOF
if [ "$SCHEME" == "c8" ]; then
  wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
  REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"; REF=subtrop_sea
else
  wm_prm $R/solver/resources/tests/mle_base_era5_G9.prm s.prm
  REG="mountains:1 cold_lowland:2 temperate_lowland:3 warm_lowland:4 great_lakes:5 shelf:6 gulf_carib:7 north_atlantic:8 south_atlantic:9"; REF=south_atlantic
fi
SERVER="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --local_duffy=1 --near_xi=4 --near_eta=9 --threads=64 --obs_coords=$D/obs_coords.txt --obs_replicates=$W/model_reps.txt"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm s.prm --work $W --np 32 \
   --regions $REG --ref $REF --server_args "$SERVER" --from_best $FINAL \
   --inner_maxfun 80 --inner_rhobeg 0.05 --inner_rhoend 1e-4
python - <<PYEOF
import json
a = json.load(open("$FINAL")); b = json.load(open("$W/final_point.json"))
names = [k[3:] for k in a if k.startswith("mu_")]
print("[selfcheck] region: mu fitted to ERA5 -> mu re-estimated from model samples")
for n in names:
    print(f"[selfcheck] {n:>18s}: {a['mu_'+n]:.4f} -> {b['mu_'+n]:.4f}  (ratio {b['mu_'+n]/a['mu_'+n]:.3f})")
print(f"[selfcheck] eta {a['eta']:.5f} -> {b['eta']:.5f}; sigma2_o {a['sigma2_o']:.5f} -> {b['sigma2_o']:.5f}")
PYEOF
