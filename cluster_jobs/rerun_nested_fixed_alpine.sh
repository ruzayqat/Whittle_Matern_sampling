#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --job-name=wm_nested
#SBATCH --output=%x_%j.log
#
# [48 cores] Supplement S2 with a known noise level: the nested-disk synthetic
# experiment fitted with sigma_o fixed at its true value 0.1, so that the six
# parameters (s, kappa, mu of the core and of the ring) are estimated.
#   - the data set of rerun_old_alpine.sh (480 replicates), three starts;
#   - NSETS further independent data sets of 480 replicates, one start each;
#   - for every data set the log-likelihood at the true parameters.
# Usage (from the repository root):
#   sbatch [site flags] cluster_jobs/rerun_nested_fixed_alpine.sh <nested dir of rerun_old_alpine.sh> [NSETS]
#   CURC Alpine: -A <account> -p amem --qos=mem-normal
# Seeds: data set i (1..NSETS) is drawn with seed SEED_BASE + i (SEED_BASE = 20261100 in the paper).
# Output: $WM_RUNS/nested_fixed_<jobid>/{main,seed_<seed>}/..., summary.json and a printed table.
set -eo pipefail
WM_REPO=${WM_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the repository root, or export WM_REPO
source $WM_REPO/cluster_jobs/env.sh
source $PYENV/bin/activate
export TLR_PRELOAD_FIRST=${TLR_PRELOAD_FIRST-$WM_SW/fakeintel/libfakeintel.so}
export SLURM_CPUS_PER_TASK=1
export TLR_BINARY=${TLR_BINARY:-$WM_REPO/solver/build_alpine/source/mpi_main_tlr_mle}
R=$WM_REPO
DRV=$R/inverse_problem/era5_large/tlr_mle_driver.py
SET=$R/inverse_problem/rerun_old/rerun_setup.py
SRC=$1                      # obs_coords.txt, obs_dummy.txt, params.json, s.prm, obs_replicates_nr480.txt
NSETS=${2:-19}
NPR=${NPR:-4}               # MPI ranks per run
PAR=$(( ${SLURM_NTASKS:-48} / NPR ))   # runs at the same time
BASE=${OUT_DIR:-$WM_RUNS/nested_fixed_${SLURM_JOB_ID:-$$}}
mkdir -p $BASE
NRAW=$(grep -vc "^#" $SRC/obs_coords.txt)
NS="--tile=512 --eps_A=1e-10 --eps_Q=1e-10 --eps_potrf=1e-10 --engine=own --near=table --local_duffy=1 --near_xi=4 --near_eta=9 --max_order=0.99 --threads=$NPR --obs_coords=$SRC/obs_coords.txt"
REG="--regions core:1 ring:2,3 --ref ring"
FIT="--fix_sigma_o 0.1 --s_lo 0.51 --s_hi 0.99 --maxfun 250 --rhobeg 0.08 --rhoend 1e-4 --inner_maxfun 80 --inner_rhoend 1e-5 --polish_maxfun 0"
# the three starts of rerun_old_alpine.sh: a generic one and two perturbations of the truth
STARTS=("--start_s 0.701 0.701 --start_kappa 0.13 0.13 --start_rho 0.864 1 --start_eta 0.047"
        "--start_s 0.85 0.58 --start_kappa 0.6 4.5 --start_rho 0.7 1 --start_eta 0.01"
        "--start_s 0.74 0.67 --start_kappa 1.6 2.0 --start_rho 0.35 1 --start_eta 0.05")
echo "nested disks with sigma_o fixed on $(hostname), $(date): $NSETS new data sets, $PAR runs at a time, $NPR ranks each"

truth() {   # $1 = work dir, $2 = replicate file: log-likelihood at the true parameters (sigma_o = 0.1, a = 1/mu_ring)
  # relative nugget of the truth: sigma_o^2 = a^2 eta mean(rho^-2), with the server's observation counts per region
  local cnt=$(grep -m1 "regions:" $1/fit*/server.log | sed -E 's/.*regions: ([0-9]+) ([0-9]+).*/\1 \2/')
  local eta=$(python -c "import sys; c, r = float(sys.argv[1]), float(sys.argv[2]); print(repr(0.01 / (0.25 * (4 * c + r) / (c + r))))" $cnt)
  python -u $DRV point --prm $SRC/s.prm --work $1/truth --np $NPR $REG --server_args "$NS --obs_replicates=$2" \
     --theta 0.8 0.62 1.0 3.0 --rho 0.5 1 --eta $eta --fixed_a --a 0.5 > $1/truth.log 2>&1 || echo "truth failed in $1"
  # the same point with the scale profiled: a should be close to 1/mu_ring = 0.5
  python -u $DRV point --prm $SRC/s.prm --work $1/truth_prof --np $NPR $REG --server_args "$NS --obs_replicates=$2" \
     --theta 0.8 0.62 1.0 3.0 --rho 0.5 1 --eta $eta > $1/truth_prof.log 2>&1 || echo "profiled truth failed in $1"
}

main_start() {   # $1 = index of the start, on the data set of rerun_old_alpine.sh
  local W=$BASE/main
  python -u $DRV fit --prm $SRC/s.prm --work $W/fit$1 --np $NPR $REG \
     --server_args "$NS --obs_replicates=$SRC/obs_replicates_nr480.txt" ${STARTS[$1]} $FIT > $W/fit$1.log 2>&1 \
     || echo "main fit $1 failed"
  if [ "$1" == "0" ]; then
    truth $W $SRC/obs_replicates_nr480.txt
    # the shape of this optimum with the noise level estimated as well (profiled scale, free relative nugget)
    python -u $DRV point --prm $SRC/s.prm --work $W/free_noise --np $NPR $REG \
       --server_args "$NS --obs_replicates=$SRC/obs_replicates_nr480.txt" --from_best $W/fit0/history.jsonl \
       --inner_maxfun 80 > $W/free_noise.log 2>&1 || echo "free-noise evaluation failed"
  fi
}

new_set() {   # $1 = seed of a new data set
  local W=$BASE/seed_$1
  mkdir -p $W
  python -u $DRV sample --prm $SRC/s.prm --work $W/gen --np $NPR $REG \
     --server_args "$NS --obs_replicates=$SRC/obs_dummy.txt" --final $SRC/params.json --n 480 --seed $1 > $W/gen.log 2>&1 \
     || { echo "sampling of seed $1 failed"; return 0; }
  python $SET reps --samples $W/gen/samples.npz --n_raw $NRAW --file $W/obs_replicates_nr480.txt >> $W/gen.log 2>&1 \
     || { echo "replicate file of seed $1 failed"; return 0; }
  python -u $DRV fit --prm $SRC/s.prm --work $W/fit1 --np $NPR $REG \
     --server_args "$NS --obs_replicates=$W/obs_replicates_nr480.txt" ${STARTS[1]} $FIT > $W/fit1.log 2>&1 \
     || echo "fit of seed $1 failed"
  truth $W $W/obs_replicates_nr480.txt
}

mkdir -p $BASE/main
running=0
for k in 0 1 2; do
  main_start $k &
  running=$((running + 1))
  sleep 3
done
for i in $(seq 1 $NSETS); do
  if [ $running -ge $PAR ]; then wait -n || true; running=$((running - 1)); fi
  new_set $((${SEED_BASE:-20261100} + i)) &
  running=$((running + 1))
  sleep 3
done
wait || true
grep -h "\[final\]" $BASE/main/free_noise.log | cut -c1-400 || true

python - $BASE <<'PYEOF'
import glob, json, math, os, sys
import numpy as np
base = sys.argv[1]
keys = ["s_core", "s_ring", "kappa_core", "kappa_ring", "mu_core", "mu_ring"]
true = dict(s_core=0.80, s_ring=0.62, kappa_core=1.0, kappa_ring=3.0, mu_core=1.0, mu_ring=2.0)

def tagged(path, tag):
    for line in open(path):
        if line.startswith(tag):
            return json.loads(line[len(tag):])
    return None

rows = []
for d in ["main"] + sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "seed_*"))):
    W = os.path.join(base, d)
    fits = []
    for f in sorted(glob.glob(os.path.join(W, "fit*", "mle_result.json"))):
        r = json.load(open(f))
        fits.append((r["best"], r["n_outer"], r["stages"][0]["msg"] if r["stages"] else "", os.path.basename(os.path.dirname(f))))
    if not fits:
        print(d, "no fit")
        continue
    for b, n, msg, name in fits:
        print("%-14s %-5s loglik %.4f  n_outer %3d  %s  sigma_o %.6f | %s" % (
            d, name, b["loglik"], n, msg, math.sqrt(b["sigma2_o"]), " ".join("%s %.4f" % (k, b[k]) for k in keys)))
    best = max(fits, key=lambda t: t[0]["loglik"])[0]
    row = dict(set=d, loglik=best["loglik"], spread=max(t[0]["loglik"] for t in fits) - min(t[0]["loglik"] for t in fits),
               **{k: best[k] for k in keys})
    try:
        t = tagged(os.path.join(W, "truth.log"), "[inner] ")
        row["loglik_true"] = t["loglik"]
        row["lr"] = 2 * (best["loglik"] - t["loglik"])
        row["sigma_o_truth"] = math.sqrt(t["sigma2_o"])
        row["a_prof_truth"] = tagged(os.path.join(W, "truth_prof.log"), "[inner] ")["a"]
    except Exception as e:  # noqa
        print(d, "truth evaluation missing:", e)
    rows.append(row)

print("\n%-14s %10s %8s %8s | %s" % ("data set", "loglik", "LR", "a(true)", " ".join("%10s" % k for k in keys)))
for r in rows:
    print("%-14s %10.2f %8.2f %8.4f | %s" % (r["set"], r["loglik"], r.get("lr", float("nan")),
                                           r.get("a_prof_truth", float("nan")), " ".join("%10.4f" % r[k] for k in keys)))
E = np.array([[r[k] for k in keys] for r in rows])
T = np.array([true[k] for k in keys])
print("%-14s %29s | %s" % ("true", "", " ".join("%10.4f" % v for v in T)))
print("%-14s %29s | %s" % ("mean", "", " ".join("%10.4f" % v for v in E.mean(axis=0))))
print("%-14s %29s | %s" % ("sd", "", " ".join("%10.4f" % v for v in E.std(axis=0, ddof=1))))
print("%-14s %29s | %s" % ("rmse", "", " ".join("%10.4f" % v for v in np.sqrt(((E - T) ** 2).mean(axis=0)))))
print("%-14s %29s | %s" % ("mean - true", "", " ".join("%10.4f" % v for v in E.mean(axis=0) - T)))
print("%-14s %29s | %s" % ("se of mean", "", " ".join("%10.4f" % v for v in E.std(axis=0, ddof=1) / math.sqrt(len(E)))))
lr = np.array([r["lr"] for r in rows if "lr" in r])
if len(lr):
    print("LR statistics 2(l_hat - l_true): mean %.2f (chi2_6 mean 6), min %.2f, max %.2f; above 12.59 (95%%): %d of %d" % (
        lr.mean(), lr.min(), lr.max(), int((lr > 12.59).sum()), len(lr)))
json.dump(dict(rows=rows, keys=keys, true=true, mean=E.mean(axis=0).tolist(), sd=E.std(axis=0, ddof=1).tolist(),
               rmse=np.sqrt(((E - T) ** 2).mean(axis=0)).tolist()), open(os.path.join(base, "summary.json"), "w"), indent=1)
print("wrote", os.path.join(base, "summary.json"))
PYEOF
echo "done $(date)"
