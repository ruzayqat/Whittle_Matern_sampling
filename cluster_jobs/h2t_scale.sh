#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=wm_h2scale
#SBATCH --output=%x_%j.log
#
# Scaling of --assembly=h2 (TLR(A) tile by tile, no dense A): the eight-region
# continental mesh c8 refined uniformly (default once: N ~ 236k DoFs, 422
# tiles of 512), one outer step and one inner evaluation at the fitted theta,
# ranks x 1 thread in the assembly phase and all allocated CPUs in the TLR
# phase.  The region-aware H2 matrix of the density needs ~480 GB at one
# refinement (a dense A would need ~370 GB): one exclusive large-memory node.
#
# Usage (from the repository root, after building solver/build_h2r):
#   sbatch [site flags] cluster_jobs/h2t_scale.sh [refinements (default 1)]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal --constraint=64c
#   (set TLR_PRELOAD_FIRST= (empty) on Intel nodes).  H2R_BUILD_DIR=build_h2r.
set -eo pipefail
R=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $R/cluster_jobs/env.sh
export WM_REPO=$R
WM_DATA=${WM_DATA:-$WM_ROOT/data}
if [ -z "$WM_SCRATCH" ]; then
  if [ -n "$SCRATCH" ]; then WM_SCRATCH=$SCRATCH/whittle_matern_runs
  elif [ -d /scratch/alpine/$USER ]; then WM_SCRATCH=/scratch/alpine/$USER/whittle_matern_runs
  else WM_SCRATCH=$WM_ROOT/scratch; fi
fi
type wm_prm >/dev/null 2>&1 || wm_prm() { # as in cluster_jobs/env.sh
  sed -e "s#@WM_DATA@#$WM_DATA#g" -e "s#@WM_REPO@#$WM_REPO#g" \
      -e "s#^\( *set Domain mesh file *= *\)[^ ]*/data/#\1$WM_DATA/#" "$1" > "$2"; }
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so} # AMD nodes; empty on Intel
export SLURM_CPUS_PER_TASK=1
NP=${SLURM_NTASKS:-64}
REF=${1:-1}
BIN=$R/solver/${H2R_BUILD_DIR:-build_h2r}/source/mpi_main_tlr_mle
ls -la $BIN
W=$WM_SCRATCH/h2scale_${SLURM_JOB_ID:-$$}
mkdir -p $W && cd $W
echo "==== h2 scaling on $(hostname), $(date), repo $R, $NP ranks, refinements $REF"
lscpu | grep -E "Model name|^Socket|^Core" || true
wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm c8.prm
sed "s/set Number of global refinements = .*/set Number of global refinements = $REF/" c8.prm > c8r.prm
grep -E "global refinements|Domain mesh file" c8r.prm
D=$WM_DATA/era5_B
# resident memory of the server ranks every 20 s
( set +e +o pipefail; while true; do
    ps -C mpi_main_tlr_mle -o rss= 2>/dev/null | awk -v t="$(date +%T)" '{s+=$1} END {printf "%s %.1f GB\n", t, s/1048576}'
    sleep 20; done ) > $W/mem.log 2>&1 &
MEMPID=$!
python -u $R/cluster_jobs/h2r_check.py --binary $BIN --np $NP --no_dump --inner \
   --prm c8r.prm --work $W/c8r$REF --regions "1;2;3;4;5;6;7;8" --ref 6 \
   --s 0.786008934481088 0.6450321313886584 0.8833503774909328 0.731136996706536 \
       0.6449381655705697 0.8625522122300395 0.99 0.99 \
   --kappa 0.005000000000000002 0.033605668741235675 0.054573161628277085 0.019231432893807913 \
           0.03522865984190248 0.07489215953160737 0.4746049124271719 0.463400952263625 \
   --obs_coords $D/obs_coords.txt --obs_replicates $D/obs_replicates_helmert.txt \
   --server_args "--tile=512 --threads=$NP --near=table" --variants h2 --label c8r$REF
kill $MEMPID 2>/dev/null || true
echo "peak resident memory of the server ranks: $(sort -k2 -n $W/mem.log | tail -1)"
echo "==== done ($(date))"
