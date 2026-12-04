#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=2
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=wm_sample
#SBATCH --output=%x_%j.log
#
# [one exclusive node] Samples of a fitted model at the observation
# points: one outer step at the fitted theta_s (Gauss orders 4/9, local-order
# Duffy rules), dense Cholesky of A, u = A^{-1} M^{1/2} z, then the figures
# comparing them with the July anomalies (maps, semivariograms, SD maps).
# Usage: sbatch [site flags] cluster_jobs/sample_alpine.sh c8|g9 <final_point.json | history.jsonl> [n] [replicates file]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal (a 48-core node is enough)
# Env: TLR_BINARY (solver/build_h2r), NORMALIZE (1: the normalized model of the revised fits; 0: the old
#      model), ASSEMBLY, NEAR_XI (4), NEAR_ETA (9), EPS (1e-10), VALIDATE (1: also the exact dense Q check).
# The replicates default to the detrended contrasts of the revised model.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
NP=${SLURM_NTASKS:-32}
export SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-2}
NCPU=${SLURM_CPUS_ON_NODE:-$(( NP * SLURM_CPUS_PER_TASK ))}
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_h2r/source/mpi_main_tlr_mle}
R=$WM_REPO
D=$WM_DATA/era5_B
SCHEME=$1
FINAL=$2
N=${3:-450}
REPS=${4:-obs_replicates_detrend.txt}
NORMALIZE=${NORMALIZE:-1}
EPS=${EPS:-1e-10}
W=$WM_RUNS/sample_${SCHEME}_$SLURM_JOB_ID
mkdir -p $W && cd $W
echo "sampling $SCHEME from $FINAL on $(hostname), $(date)"
if [ "$SCHEME" == "c8" ]; then
  wm_prm $R/solver/resources/tests/mle_base_era5_C8.prm s.prm
  REG="cold_land:1 highplains:2 midlat_land:3 subtrop_land:4 lakes_stl:5 shelf:6 subtrop_sea:7 tropical:8"; REF=subtrop_sea
else
  wm_prm $R/solver/resources/tests/mle_base_era5_G9.prm s.prm
  REG="mountains:1 cold_lowland:2 temperate_lowland:3 warm_lowland:4 great_lakes:5 shelf:6 gulf_carib:7 north_atlantic:8 south_atlantic:9"; REF=south_atlantic
fi
ASSEMBLY=${ASSEMBLY:-$( [ -f $WM_RUNS/assembly.txt ] && cat $WM_RUNS/assembly.txt || echo direct )}   # far-field route: route test, see README Section 6
SERVER="--tile=512 --eps_A=$EPS --eps_Q=$EPS --eps_potrf=$EPS --engine=own --assembly=$ASSEMBLY --near=table --local_duffy=1 --near_xi=${NEAR_XI:-4} --near_eta=${NEAR_ETA:-9} --max_order=0.99 --threads=$NCPU --normalize=$NORMALIZE --obs_coords=$D/obs_coords.txt --obs_replicates=$D/$REPS"
VAL=""; [ "${VALIDATE:-1}" == "1" ] && VAL="--validate"
echo "$NP ranks x $SLURM_CPUS_PER_TASK threads, $NCPU CPUs, assembly $ASSEMBLY, normalize $NORMALIZE, replicates $REPS, binary $TLR_BINARY"
python -u $R/inverse_problem/era5_large/tlr_mle_driver.py sample --prm s.prm --work $W --np $NP \
   --regions $REG --ref $REF --server_args "$SERVER" --final $FINAL --n $N $VAL
cd $R/inverse_problem/era5_large
DT=""; [ "$REPS" == "obs_replicates_detrend.txt" ] && DT="--detrend"
python -u make_era5_samples_figure.py --samples $W/samples.npz --out $W/era5_B_samples_$SCHEME --contrasts $D/$REPS $DT --paper
echo "done $(date)"
