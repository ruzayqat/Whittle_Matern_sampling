#!/usr/bin/env python3
"""
Unified convergence test runner for the Whittle-Matern project.

Replaces the 7 individual bash scripts in solver/resources/latex/ with a
single YAML-driven orchestrator.

Usage:
    python3 scripts/run_convergence.py --list                  # List all suites
    python3 scripts/run_convergence.py exponential             # Run one suite
    python3 scripts/run_convergence.py all                     # Run all suites
    python3 scripts/run_convergence.py --dry-run exponential   # Preview commands
    python3 scripts/run_convergence.py --build-dir PATH weak   # Custom build dir
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is required. Install with: pip install pyyaml")
    sys.exit(1)


def load_config(config_path):
    """Load the YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_paths(args):
    """Resolve project root, build dir, test binary, and latex dir."""
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    if args.build_dir:
        build_dir = Path(args.build_dir).resolve()
    else:
        # Auto-detect build directory
        candidates = [
            project_root / "solver" / "build",
            project_root / "build",
        ]
        build_dir = None
        for c in candidates:
            if (c / "tests" / "mpi-tests").exists():
                build_dir = c
                break
        if build_dir is None:
            print("ERROR: Could not auto-detect build directory.")
            print("  Build first: cd solver && mkdir -p build && cd build && cmake .. && ninja")
            print("  Then run with: --build-dir solver/build")
            sys.exit(1)

    test_bin = build_dir / "tests" / "mpi-tests"
    if not test_bin.exists():
        print(f"ERROR: Test binary not found at {test_bin}")
        print("  Build first: cd solver/build && ninja")
        sys.exit(1)

    latex_dir = project_root / "solver" / "resources" / "latex"
    output_dir = latex_dir / "output_files"
    output_dir.mkdir(parents=True, exist_ok=True)

    return project_root, build_dir, test_bin, latex_dir, output_dir


def clean_value(s):
    """Remove dots from s-value for use in filenames."""
    return str(s).replace(".", "")


def run_command(cmd, env, dry_run, cwd=None):
    """Run a shell command, or print it if dry-run."""
    cmd_str = " ".join(cmd)
    env_str = " ".join(f"{k}={v}" for k, v in env.items())
    full_cmd = f"{env_str} {cmd_str}"

    if dry_run:
        print(f"  [DRY-RUN] {full_cmd}")
        return 0

    print(f"  Running: {full_cmd[:120]}...")
    result = subprocess.run(
        cmd,
        env={**os.environ, **{k: str(v) for k, v in env.items()}},
        cwd=cwd,
        capture_output=False,
    )
    return result.returncode


def run_standard_suite(suite, test_bin, latex_dir, output_dir, args):
    """Run a standard suite with s_values x levels iteration."""
    s_values = suite.get("s_values", [])
    levels = suite.get("levels", [])
    np_per_level = suite.get("np_per_level", [4] * len(levels))
    env_template = suite.get("env", {})
    defaults = suite.get("defaults", {})
    output_cfg = suite.get("output", {})
    test_filter = suite["test_filter"]

    if not s_values:
        s_values = [None]  # single pass without S_VALUE

    for s in s_values:
        s_clean = clean_value(s) if s is not None else ""
        print(f"\n{'='*50}")
        if s is not None:
            print(f"  s = {s}")
        print(f"{'='*50}")

        for i, level in enumerate(levels):
            np_val = np_per_level[min(i, len(np_per_level) - 1)]
            print(f"  Level {level} with {np_val} MPI processes")

            # Resolve template variables
            resolved_env = {}
            for key, template in env_template.items():
                resolved_env[key] = template.format(
                    s=s if s is not None else "",
                    S_VALUE_clean=s_clean,
                    level=level,
                    n_samples=defaults.get("n_samples", 500),
                    dat_file=str(latex_dir / output_cfg.get("data_pattern", "output.dat").format(
                        S_VALUE_clean=s_clean, LEVEL=level)),
                )

            cmd = [
                "mpirun", "-np", str(np_val),
                str(test_bin),
                f"--gtest_filter={test_filter}",
            ]

            ret = run_command(cmd, resolved_env, args.dry_run, cwd=str(output_dir))
            if ret != 0 and not args.dry_run:
                print(f"  WARNING: Test exited with code {ret}")
            print()


def run_grouped_suite(suite, test_bin, latex_dir, output_dir, args):
    """Run a suite with grouped refinement levels (e.g., square_solution)."""
    groups = suite.get("grouped_levels", [])
    env_template = suite.get("env", {})
    defaults = suite.get("defaults", {})
    output_cfg = suite.get("output", {})
    test_filter = suite["test_filter"]

    for group in groups:
        min_level = group["min_level"]
        max_level = group["max_level"]
        np_val = group["np"]
        print(f"\n  Group: levels {min_level}→{max_level} with {np_val} MPI processes")

        resolved_env = {}
        for key, template in env_template.items():
            resolved_env[key] = template.format(
                min_level=min_level,
                max_level=max_level,
                n_samples=defaults.get("n_samples", 500),
                dat_file=str(latex_dir / output_cfg.get("data_pattern", "output.dat")),
            )

        cmd = [
            "mpirun", "-np", str(np_val),
            str(test_bin),
            f"--gtest_filter={test_filter}",
        ]

        ret = run_command(cmd, resolved_env, args.dry_run, cwd=str(output_dir))
        if ret != 0 and not args.dry_run:
            print(f"  WARNING: Test exited with code {ret}")
        print()

    # Post-processing: compute convergence rates if data file exists
    if not args.dry_run and "rate_pattern" in output_cfg:
        dat_file = latex_dir / output_cfg.get("data_pattern", "output.dat")
        rate_file = latex_dir / output_cfg["rate_pattern"]
        if dat_file.exists():
            print(f"  Computing convergence rates → {rate_file.name}")
            compute_rates(dat_file, rate_file)
        else:
            print(f"  WARNING: Data file {dat_file} not found, skipping rate computation")


def compute_rates(dat_file, rate_file):
    """Compute convergence rates from a .dat file."""
    try:
        with open(dat_file, "r") as f:
            lines = f.readlines()

        # Parse header
        header = None
        data_rows = []
        for line in lines:
            line = line.strip()
            if line.startswith("#"):
                header = line.lstrip("#").strip()
            elif line:
                parts = line.split()
                if len(parts) >= 2:
                    data_rows.append([float(x) for x in parts])

        if len(data_rows) < 2:
            print(f"  Not enough data rows ({len(data_rows)}) for rate computation")
            return

        dim = 2  # spatial dimension
        with open(rate_file, "w") as out:
            out.write(f"# Convergence rates computed from {dat_file.name}\n")
            out.write(f"# rate = log(e_prev/e_cur) / ((1/{dim}) * log(ndofs_cur/ndofs_prev))\n")
            for i in range(1, len(data_rows)):
                ndofs_prev, ndofs_cur = data_rows[i - 1][0], data_rows[i][0]
                err_prev, err_cur = data_rows[i - 1][1], data_rows[i][1]
                if err_cur > 0 and err_prev > 0 and ndofs_cur > ndofs_prev:
                    rate = (err_prev / err_cur).log() / ((1.0 / dim) * (ndofs_cur / ndofs_prev).log())
                    out.write(f"level_pair {i-1}→{i}: rate = {rate:.4f}\n")
        print(f"  Rates written to {rate_file}")

    except Exception as e:
        print(f"  WARNING: Rate computation failed: {e}")


def run_post_commands(suite, latex_dir, args):
    """Run post-processing commands defined in suite config."""
    for cmd_template in suite.get("output", {}).get("post_commands", []):
        cmd_str = cmd_template.format(latex_dir=latex_dir)
        if args.dry_run:
            print(f"  [DRY-RUN] {cmd_str}")
        else:
            print(f"  Post-processing: {cmd_str}")
            subprocess.run(cmd_str, shell=True, cwd=str(latex_dir))


def list_suites(config):
    """Print all registered test suites."""
    suites = config.get("suites", {})
    print(f"\n{'Suite':<25} {'Category':<15} Description")
    print("-" * 80)
    for name, suite in suites.items():
        cat = suite.get("category", "—")
        desc = suite.get("description", "—")
        print(f"  {name:<25} {cat:<15} {desc}")
    print(f"\n  {len(suites)} suites registered.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Unified convergence test runner for Whittle-Matern project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --list                     List all available test suites
  %(prog)s exponential                Run exponential convergence suite
  %(prog)s --dry-run kappa_zero       Preview commands without executing
  %(prog)s --build-dir build all      Run all suites with custom build dir
  %(prog)s weak                       Run weak convergence suite
        """,
    )
    parser.add_argument(
        "suite",
        nargs="?",
        default="all",
        help="Suite name to run (use 'all' for all suites, --list to see options)",
    )
    parser.add_argument(
        "--build-dir",
        default=None,
        help="Path to build directory (auto-detected if omitted)",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered test suites and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Run only suites in this category (convergence, sampling)",
    )
    args = parser.parse_args()

    # Locate config file
    script_dir = Path(__file__).resolve().parent
    config_path = script_dir / "convergence_suites.yaml"
    if not config_path.exists():
        print(f"ERROR: Config file not found at {config_path}")
        sys.exit(1)

    config = load_config(config_path)
    suites = config.get("suites", {})

    # --list mode
    if args.list:
        list_suites(config)
        return

    # Resolve paths
    project_root, build_dir, test_bin, latex_dir, output_dir = resolve_paths(args)

    print(f"Project root : {project_root}")
    print(f"Build dir    : {build_dir}")
    print(f"Test binary  : {test_bin}")
    print(f"Output dir   : {output_dir}")
    if args.dry_run:
        print("Mode         : DRY-RUN (no commands executed)")
    print()

    # Determine which suites to run
    if args.suite == "all":
        selected = list(suites.keys())
    elif args.suite in suites:
        selected = [args.suite]
    else:
        print(f"ERROR: Unknown suite '{args.suite}'")
        print(f"Available suites: {', '.join(suites.keys())}")
        print("Use --list to see details.")
        sys.exit(1)

    # Filter by category if specified
    if args.category:
        selected = [
            s for s in selected
            if suites[s].get("category") == args.category
        ]
        if not selected:
            print(f"No suites found in category '{args.category}'")
            sys.exit(1)

    # Run each selected suite
    for name in selected:
        suite = suites[name]
        desc = suite.get("description", name)
        print(f"\n{'#'*60}")
        print(f"  Suite: {name} — {desc}")
        print(f"{'#'*60}")

        if "grouped_levels" in suite:
            run_grouped_suite(suite, test_bin, latex_dir, output_dir, args)
        else:
            run_standard_suite(suite, test_bin, latex_dir, output_dir, args)

        run_post_commands(suite, latex_dir, args)

    print(f"\n{'='*60}")
    print("All suites completed.")
    if not args.dry_run:
        print(f"Data files in: {latex_dir}/")
        print(f"VTU/PVTU output in: {output_dir}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
