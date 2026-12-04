#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=3
#SBATCH --mem=700G
#SBATCH --time=04:00:00
#SBATCH --job-name=wm_finalb
#SBATCH --output=%x_%j.log
#
# [48 cores] High-accuracy re-evaluation of the best point of the fits of
# run_mle_c8_buffer_alpine.sh (near-field Gauss orders 4/9, tolerance 1e-12,
# inner search with a large budget started at the stored scale ratios and
# nuggets), then N samples of the fitted model at the observation points with
# the dense-factorization check, and the model-check figures.
# Usage (from the repository root):
#   sbatch [site flags] cluster_jobs/final_eval_c8_buffer_alpine.sh "<history.jsonl> [more histories]" [tag] [N]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal
# The best outer record over all given histories is used.
# Env: OBS_DIR, ASSEMBLY, EPS (1e-12), INNER_MAXFUN (400), NEAR_XI (4), NEAR_ETA (9), TLR_BINARY, SKIP_SAMPLE,
#      MESH_FILE (another mesh of domain B with the same regions);
#      POINT_JSON (an existing final_point.json: no re-evaluation, only samples and figures), VALIDATE (1),
#      SEED (20261124, seed of the samples), OUT_DIR (output folder),
#      FIG_ARGS (default "--match --no_ratio": the statistics use all N samples, the maps show the
#      four years with the closest of all N samples).
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
NP=${NP:-${SLURM_NTASKS:-16}}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-3}
NCPU=$(( ${SLURM_NTASKS:-$NP} * SLURM_CPUS_PER_TASK ))
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_h2r/source/mpi_main_tlr_mle}
R=$WM_REPO
D=${OBS_DIR:-$WM_DATA/era5_B_m4}
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo h2 )}
EPS=${EPS:-1e-12}
HISTS=$1
N=${3:-450}
W=${OUT_DIR:-$WM_RUNS/final_c8_buf_${2:-final}_${SLURM_JOB_ID:-$$}}
mkdir -p $W && cd $W
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
# another mesh of the same domain and regions (e.g. a finer one from mesh_c8_alpine.sh)
[ -n "$MESH_FILE" ] && sed -i "s#set Domain mesh file .*#set Domain mesh file             = $MESH_FILE#" s.prm
REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-4} --near_eta=${NEAR_ETA:-9} --max_order=0.99 --threads=$NCPU --obs_coords=$D/obs_coords.txt --obs_replicates=$D/obs_replicates_detrend.txt"
if [ -z "$POINT_JSON" ]; then
# best outer record over the given histories (or a start/final point json)
python - $HISTS <<'PYEOF'
import json, sys
best = None
for p in sys.argv[1:]:
    if p.endswith(".jsonl"):
        for line in open(p):
            d = json.loads(line)
            if d.get("kind") == "outer" and (best is None or d["loglik"] > best["loglik"]):
                best = dict(d, source=p)
    else:
        d = json.load(open(p))
        if best is None or d.get("loglik", -1e300) > best["loglik"]:
            best = dict(d, source=p)
json.dump(best, open("start_point.json", "w"), indent=1)
print("best point: loglik %.4f from %s" % (best["loglik"], best["source"]))
PYEOF
echo "final evaluation on $(hostname): $NP ranks, $NCPU CPUs, assembly $ASSEMBLY, eps $EPS, observations $D"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm s.prm --work $W --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" --from_best $W/start_point.json \
   --inner_maxfun ${INNER_MAXFUN:-400} --inner_rhobeg ${INNER_RHOBEG:-0.05} --inner_rhoend 1e-4
else
  cp $POINT_JSON $W/final_point.json
  echo "samples at $POINT_JSON on $(hostname): $NP ranks, $NCPU CPUs, assembly $ASSEMBLY, eps $EPS, observations $D"
fi
[ "${SKIP_SAMPLE:-0}" == "1" ] && exit 0
mkdir -p $W/sample
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py sample --prm s.prm --work $W/sample --np $NP \
   --regions $REG --ref subtrop_sea --server_args "$SERVER" --final $W/final_point.json --n $N --seed ${SEED:-20261124} \
   $( [ "${VALIDATE:-1}" == "1" ] && echo --validate )
cd $R/inverse_problem/era5_large
python -u make_era5_samples_figure.py --samples $W/sample/samples.npz --out $W/era5_B_samples_c8 --data $D \
   --contrasts $D/obs_replicates_detrend.txt --detrend --paper --zoom ${FIG_ARGS---match --no_ratio}
echo "done $(date)"
