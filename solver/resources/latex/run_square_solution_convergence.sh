#!/bin/bash
# =============================================================================
# Run square-domain solution self-convergence and plot error vs ndofs.
#
# Computes consecutive-pair self-convergence errors (like rates_L2_M in
# FEM_conv_variable_final.m): for each pair (l, l+1),
#   rmsE = sqrt( E[ ||u_{l+1} - P_{l+1,l} u_l ||^2_{M_{l+1}} ] )
#
# Each pair is run as part of a "group" — consecutive pairs that share the
# same NP (from NP_POLICY) are batched into a single mpirun to avoid
# reassembling shared levels.
#
# Override with env vars, e.g.:
#   N_SAMPLES=500 MIN_LEVEL=2 LEVEL=6 NP_POLICY="4 8 16 16 32 32 32" \
#     bash run_square_solution_convergence.sh
#
# Output .dat file format (one row per consecutive pair):
#   ndofs_fine  err_global  err_box0.5  err_box0.625  err_box0.75  err_box0.875
#
# After the C++ runs, this script parses the .dat file and writes a
# human-readable convergence-rate report to RATE_FILE.
#
# Rate formula:  rate = log(e_prev / e_cur) / ( (1/dim) * log(ndofs_cur / ndofs_prev) )
# This is equivalent to the rate w.r.t. h since h ~ ndofs^{-1/dim}.
# For uniform refinement where h halves each step: rate = -diff(log(rmsE))/log(2).
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
TEST_BIN="${BUILD_DIR}/tests/mpi-tests"

N_SAMPLES="${N_SAMPLES:-500}"
MIN_LEVEL="${MIN_LEVEL:-2}"
LEVEL="${LEVEL:-6}"
DIM="${DIM:-2}"

# NP_POLICY: space-separated list of MPI process counts by level index.
# level 0 -> 1st entry, level 1 -> 2nd, etc.  Levels beyond the list
# reuse the last entry.  All values must be powers of 2.
# Default: levels 0-1 use 4/8, levels 2-3 use 16, levels >=4 use 32.
NP_POLICY="${NP_POLICY:-4 8 16 16 32 32 32}"

DAT_FILE="${DAT_FILE:-${SCRIPT_DIR}/square_sol_conv.dat}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/square_sol_conv.log}"
TEX_FILE="${TEX_FILE:-${SCRIPT_DIR}/square_sol_conv_table.tex}"
RATE_FILE="${RATE_FILE:-${SCRIPT_DIR}/square_sol_conv_rates.txt}"

PLOT_SCRIPT="${ROOT_DIR}/solver/resources/python/plot_square_solution_convergence.py"

# ---------------------------------------------------------------------------
# get_np: look up the NP for a given level from NP_POLICY.
# Levels beyond the list reuse the last entry.
# ---------------------------------------------------------------------------
get_np() {
  local level="$1"
  local -a arr
  read -r -a arr <<< "${NP_POLICY}"
  if (( level < ${#arr[@]} )); then
    echo "${arr[$level]}"
  else
    echo "${arr[$(( ${#arr[@]} - 1 ))]}"
  fi
}

pick_plot_python() {
  if command -v python3 >/dev/null 2>&1; then
    echo "python3"
    return
  fi

  if command -v pvpython >/dev/null 2>&1; then
    echo "pvpython"
    return
  fi

  for candidate in /Applications/ParaView*.app/Contents/bin/pvpython; do
    if [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return
    fi
  done

  echo ""
}

# ---------------------------------------------------------------------------
# compute_rates_from_dat: parse DAT_FILE and write a convergence-rate report
# Uses ndofs-based rate: rate = log(e1/e2) / ( (1/dim) * log(n2/n1) )
# ---------------------------------------------------------------------------
compute_rates_from_dat() {
  local dat_file="$1"
  local rate_file="$2"
  local dim="$3"

  python3 - "${dat_file}" "${rate_file}" "${dim}" <<'PYEOF'
import sys, math, os

dat_file  = sys.argv[1]
rate_file = sys.argv[2]
dim       = int(sys.argv[3])

# Parse the dat file
rows = []
header_cols = None
with open(dat_file) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            # Parse header to get column names
            header_cols = line[1:].split()
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        rows.append(vals)

if not rows:
    print(f"WARNING: no data rows in {dat_file}", file=sys.stderr)
    sys.exit(0)

# Filter out rows where errors are zero
data_rows = [r for r in rows if all(v > 0 for v in r[1:])]
if not data_rows:
    print(f"WARNING: all errors are zero in {dat_file}", file=sys.stderr)
    sys.exit(0)

# Determine column names
n_cols = len(data_rows[0])
if header_cols and len(header_cols) == n_cols:
    col_names = header_cols
else:
    col_names = ["ndofs", "err_left", "err_right", "err_global"]
    for i in range(4, n_cols):
        col_names.append(f"err_box{i-3}")

n_err_cols = n_cols - 1  # first column is ndofs

with open(rate_file, "w") as out:
    out.write("=" * 90 + "\n")
    out.write("Square Solution Self-Convergence Rates (consecutive pairs)\n")
    out.write(f"  dim = {dim},  rate = log(e_prev/e_cur) / ((1/{dim}) * log(ndofs_cur/ndofs_prev))\n")
    out.write(f"  i.e. rate w.r.t. h where h ~ ndofs^(-1/{dim})\n")
    out.write("=" * 90 + "\n\n")

    # --- Table of errors ---
    out.write("--- Errors ---\n")
    hdr = f"{'level':>6s}  {'ndofs':>10s}"
    for c in range(1, n_cols):
        hdr += f"  {col_names[c]:>14s}"
    out.write(hdr + "\n")
    out.write("-" * len(hdr) + "\n")

    for idx, r in enumerate(data_rows):
        line = f"{idx:>6d}  {int(r[0]):>10d}"
        for c in range(1, n_cols):
            line += f"  {r[c]:>14.6e}"
        out.write(line + "\n")

    # --- Table of rates ---
    out.write("\n--- Convergence Rates (w.r.t. h) ---\n")
    hdr2 = f"{'levels':>10s}  {'ndofs_ratio':>12s}"
    for c in range(1, n_cols):
        hdr2 += f"  {('rate_' + col_names[c]):>14s}"
    out.write(hdr2 + "\n")
    out.write("-" * len(hdr2) + "\n")

    for i in range(1, len(data_rows)):
        r_prev = data_rows[i - 1]
        r_cur  = data_rows[i]
        n_prev = r_prev[0]
        n_cur  = r_cur[0]

        if n_cur <= n_prev:
            continue

        log_h_ratio = (1.0 / dim) * math.log(n_cur / n_prev)
        pair_str = f"{i-1},{i}"
        ndofs_ratio = n_cur / n_prev

        line = f"{pair_str:>10s}  {ndofs_ratio:>12.2f}"
        for c in range(1, n_cols):
            e_prev = r_prev[c]
            e_cur  = r_cur[c]
            if e_prev > 0 and e_cur > 0 and log_h_ratio > 0:
                rate = math.log(e_prev / e_cur) / log_h_ratio
                line += f"  {rate:>14.4f}"
            else:
                line += f"  {'---':>14s}"
        out.write(line + "\n")

    out.write("\n")
    out.write("=" * 90 + "\n")

print(f"Rates written to {rate_file}")
PYEOF
}

# ---------------------------------------------------------------------------
# generate_latex_table: write a LaTeX table with errors and rates
# ---------------------------------------------------------------------------
generate_latex_table() {
  local dat_file="$1"
  local tex_file="$2"
  local dim="$3"

  python3 - "${dat_file}" "${tex_file}" "${dim}" <<'PYEOF'
import sys, math

dat_file = sys.argv[1]
tex_file = sys.argv[2]
dim      = int(sys.argv[3])

rows = []
header_cols = None
with open(dat_file) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            header_cols = line[1:].split()
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            vals = [float(x) for x in parts]
        except ValueError:
            continue
        rows.append(vals)

data_rows = [r for r in rows if all(v > 0 for v in r[1:])]
if not data_rows:
    sys.exit(0)

n_cols = len(data_rows[0])
if header_cols and len(header_cols) == n_cols:
    col_names = header_cols
else:
    col_names = ["ndofs_fine", "err_global"]
    for i in range(2, n_cols):
        col_names.append(f"err_box{i-1}")

n_err = n_cols - 1

with open(tex_file, "w") as out:
    out.write("% Auto-generated by run_square_solution_convergence.sh\n")
    out.write("\\begin{table}[ht]\n")
    out.write("\\centering\n")
    out.write("\\caption{Square solution self-convergence.}\n")
    out.write("\\label{tab:square_sol_conv}\n")

    col_spec = "r" + "cc" * n_err
    out.write("\\begin{tabular}{" + col_spec + "}\n")
    out.write("\\hline\n")

    hdr_parts = ["$n_{\\mathrm{dofs}}$"]
    for c in range(1, n_cols):
        short = col_names[c].replace("error_", "e_{").replace("err_", "e_{") + "}"
        hdr_parts.append("$" + short + "$")
        hdr_parts.append("rate")
    out.write(" & ".join(hdr_parts) + " \\\\\n")
    out.write("\\hline\n")

    for idx, r in enumerate(data_rows):
        parts = [str(int(r[0]))]
        for c in range(1, n_cols):
            parts.append(f"{r[c]:.4e}")
            if idx == 0:
                parts.append("--")
            else:
                r_prev = data_rows[idx - 1]
                e_prev, e_cur = r_prev[c], r[c]
                n_prev, n_cur = r_prev[0], r[0]
                if e_prev > 0 and e_cur > 0 and n_cur > n_prev:
                    rate = math.log(e_prev / e_cur) / ((1.0/dim) * math.log(n_cur / n_prev))
                    parts.append(f"{rate:.3f}")
                else:
                    parts.append("--")
        out.write(" & ".join(parts) + " \\\\\n")

    out.write("\\hline\n")
    out.write("\\end{tabular}\n")
    out.write("\\end{table}\n")

print(f"LaTeX table written to {tex_file}")
PYEOF
}


if [[ ! -x "${TEST_BIN}" ]]; then
  echo "ERROR: test binary not found: ${TEST_BIN}"
  echo "Build first: cmake --build ${BUILD_DIR} --target mpi-integral_fractional_laplaican-tests"
  exit 1
fi

mkdir -p "$(dirname "${DAT_FILE}")"
: > "${DAT_FILE}"
: > "${LOG_FILE}"

# ---------------------------------------------------------------------------
# compute_run_groups: group consecutive pairs by NP to minimize assemblies.
# Each pair (l, l+1) uses the fine level's NP (= get_np(l+1)).
# Consecutive pairs with the same NP share a single mpirun so that
# shared levels are assembled only once.
#
# Outputs one line per group: "min_level fine_level np"
# ---------------------------------------------------------------------------
compute_run_groups() {
  python3 -c "
import math

min_level = ${MIN_LEVEL}
fine_level = ${LEVEL}
np_policy = [int(x) for x in '${NP_POLICY}'.split()]
min_dofs_per_rank = 300

def get_np(l):
    if l < len(np_policy):
        return np_policy[l]
    return np_policy[-1]

def est_ndofs(l):
    return 128 * 4**l + 16 * 2**l + 1

def safe_np(l):
    '''Largest power-of-2 np such that each rank has >= min_dofs_per_rank DOFs.'''
    ndofs = est_ndofs(l)
    target = ndofs // min_dofs_per_rank
    if target < 1:
        return 1
    return 1 << int(math.log2(target))

# For each pair (l, l+1), compute the effective NP:
# the fine level's policy NP, clamped by the coarse level's safety limit.
pair_nps = []
for l in range(min_level, fine_level):
    policy_np = get_np(l + 1)
    clamped_np = min(policy_np, safe_np(l))
    pair_nps.append(clamped_np)

# Group consecutive pairs with the same effective NP
groups = []
i = 0
while i < len(pair_nps):
    grp_np = pair_nps[i]
    grp_start = min_level + i
    j = i
    while j < len(pair_nps) and pair_nps[j] == grp_np:
        j += 1
    grp_end = min_level + j  # fine_level of last pair in group
    groups.append((grp_start, grp_end, grp_np))
    i = j

for g_min, g_fine, g_np in groups:
    print(f'{g_min} {g_fine} {g_np}')
"
}

# ---------------------------------------------------------------------------
# Print run plan and execute
# ---------------------------------------------------------------------------
echo "============================================================"
echo "Square Solution Self-Convergence"
echo "  BUILD_DIR          = ${BUILD_DIR}"
echo "  N_SAMPLES          = ${N_SAMPLES}"
echo "  MIN_LEVEL          = ${MIN_LEVEL}"
echo "  LEVEL (finest)     = ${LEVEL}"
echo "  DIM                = ${DIM}"
echo "  NP_POLICY          = ${NP_POLICY}"
echo "  DAT_FILE           = ${DAT_FILE}"
echo "  LOG_FILE           = ${LOG_FILE}"
echo "  TEX_FILE           = ${TEX_FILE}"
echo "  RATE_FILE          = ${RATE_FILE}"
echo ""
echo "--- Grouped run plan ---"

run_groups=$(compute_run_groups)
while read -r g_min g_fine g_np; do
  n_pairs=$(( g_fine - g_min ))
  echo "  Run: levels ${g_min}-${g_fine} (${n_pairs} pair(s)), NP=${g_np}"
done <<< "${run_groups}"
echo "============================================================"

# Write DAT header
echo "# ndofs_fine err_global err_box0.5 err_box0.625 err_box0.75 err_box0.875" > "${DAT_FILE}"

overall_status=0

while read -r g_min g_fine g_np; do
  group_dat=$(mktemp)

  echo "" | tee -a "${LOG_FILE}"
  echo "--- Run: levels ${g_min}-${g_fine}, NP=${g_np} ---" | tee -a "${LOG_FILE}"

  group_status=0
  if ! MIN_LEVEL="${g_min}" LEVEL="${g_fine}" N_SAMPLES="${N_SAMPLES}" DAT_FILE="${group_dat}" \
      mpirun --oversubscribe -np "${g_np}" "${TEST_BIN}" \
      --gtest_filter="MPISquareTest.SolutionSelfConvergence" \
      < /dev/null 2>&1 | tee -a "${LOG_FILE}"; then
    group_status=1
    overall_status=1
  fi

  if [[ "${group_status}" -eq 0 && -s "${group_dat}" ]]; then
    # Append data rows (skip header lines)
    grep -v '^#' "${group_dat}" | grep -v '^$' >> "${DAT_FILE}" || true
    echo "  Run levels ${g_min}-${g_fine}: success" | tee -a "${LOG_FILE}"
  else
    echo "  Run levels ${g_min}-${g_fine}: FAILED" | tee -a "${LOG_FILE}"
  fi
  rm -f "${group_dat}"
done <<< "${run_groups}"

echo "" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"
echo "Run summary:" | tee -a "${LOG_FILE}"
if [[ "${overall_status}" -eq 0 ]]; then
  echo "  Status:            all groups succeeded" | tee -a "${LOG_FILE}"
else
  echo "  Status:            some groups FAILED" | tee -a "${LOG_FILE}"
fi
echo "  Data file:         ${DAT_FILE}" | tee -a "${LOG_FILE}"
echo "  Log file:          ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "============================================================" | tee -a "${LOG_FILE}"

if [[ "${overall_status}" -ne 0 ]]; then
  exit 1
fi

# --- Compute and display convergence rates ---
echo "" | tee -a "${LOG_FILE}"
echo "Computing convergence rates ..." | tee -a "${LOG_FILE}"
compute_rates_from_dat "${DAT_FILE}" "${RATE_FILE}" "${DIM}"
echo "Saved rates: ${RATE_FILE}" | tee -a "${LOG_FILE}"
cat "${RATE_FILE}" | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "Generating LaTeX table ..." | tee -a "${LOG_FILE}"
generate_latex_table "${DAT_FILE}" "${TEX_FILE}" "${DIM}"
echo "Saved LaTeX table: ${TEX_FILE}" | tee -a "${LOG_FILE}"

plot_python="$(pick_plot_python)"
if [[ -z "${plot_python}" ]]; then
  echo "WARNING: No python3/pvpython found. Skipping convergence plot generation." | tee -a "${LOG_FILE}"
  exit 0
fi

if [[ ! -f "${PLOT_SCRIPT}" ]]; then
  echo "WARNING: Plot script not found: ${PLOT_SCRIPT}" | tee -a "${LOG_FILE}"
  exit 0
fi

echo "" | tee -a "${LOG_FILE}"
echo "Generating convergence plot with ${plot_python} ..." | tee -a "${LOG_FILE}"
"${plot_python}" "${PLOT_SCRIPT}" "${DAT_FILE}" "square_sol_conv" 2>&1 | tee -a "${LOG_FILE}"

echo "Done." | tee -a "${LOG_FILE}"
