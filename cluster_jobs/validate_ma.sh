#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_val_ma
#SBATCH --output=%x_%j.log
#
# Validation of the TLR likelihood server against the reference (collocation)
# likelihood of mpi_main_likelihood on the paper's Massachusetts mesh
# (ma_domain_fine.vtk, 7,071 DoF, n_o = 72) at the Table 1 estimates.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
R=$WM_REPO
B=$R/solver/build/source
W=$WM_SCRATCH/validate_ma_$SLURM_JOB_ID
mkdir -p $W && cd $W
DATA=$R/inverse_problem/mle/data
S_L=0.701; S_W=0.796; K_L=0.130; K_W=0.246; MU_L=0.190; MU_W=0.220; ETA=0.047

# 1) reference: n_o CG solves + dense n_o x n_o Cholesky (lumped mass), tight CG tolerance
wm_prm $R/solver/resources/tests/mle_validate_ma_fine.prm ref.prm
wm_prm $R/solver/resources/tests/mle_validate_ma_fine.prm base.prm
cat >> ref.prm <<EOF

subsection Covariance Settings
  set Observation coords file       = $DATA/obs_coords.txt
  set Order override list           = 1:$S_L, 3:$S_L, 2:$S_W, 4:$S_W
  set Kappa override list           = 1:$K_L, 3:$K_L, 2:$K_W, 4:$K_W
  set Likelihood output file        = $W/loglik_ref.txt
  set Relative nugget eta           = $ETA
  set Mu override list              = 1:$MU_L, 3:$MU_L, 2:$MU_W, 4:$MU_W
  set Observation replicates file   = $DATA/obs_replicates.txt
end
EOF
t0=$(date +%s)
mpirun --bind-to none -np 16 $B/mpi_main_likelihood ref.prm used_ref.prm > ref.log 2>&1
echo "reference done in $(( $(date +%s) - t0 )) s"
cat loglik_ref.txt

# 2) TLR server, Algorithm 1, fixed scale a = 1/mu_water (same parameters), with dense checks
RHO=$(python -c "print($MU_L/$MU_W)"); A=$(python -c "print(1/$MU_W)")
for EXQ in 0 1; do
  t0=$(date +%s)
  python $R/inverse_problem/era5_large/tlr_mle_driver.py point --prm $W/base.prm \
     --work $W/tlr_exactq$EXQ --np 16 \
     --server_args "--tile=256 --eps_A=1e-12 --eps_Q=1e-12 --eps_potrf=1e-12 --dense_check=1 --exact_q=$EXQ --assembly=h2 --obs_coords=$DATA/obs_coords.txt --obs_replicates=$DATA/obs_replicates.txt" \
     --theta $S_L $S_W $K_L $K_W --rho $RHO 1 --eta $ETA --fixed_a --a $A
  echo "TLR (exact_q=$EXQ) done in $(( $(date +%s) - t0 )) s"
done
grep -h "log det\|outer s=\|Algorithm 1\|observations" $W/tlr_exactq*/server.log
