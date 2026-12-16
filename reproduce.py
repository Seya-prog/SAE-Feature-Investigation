"""Single-command end-to-end reproduction script for the SAE Feature Investigation.

Usage:
    python reproduce.py                  # Reproduce from frozen config (default)
    python reproduce.py --rebuild-dev    # Also regenerate dev candidate_log.json & frozen_config.json

By default, this script preserves the pre-registered config/frozen_config.json and data/prompts.json,
verifies their SHA-256 integrity, runs all held-out causal interventions and random-direction controls,
computes intact-pair bootstrap statistics, regenerates all figures, and compiles report/report.pdf.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(script_rel: str, env: dict):
    cmd = [sys.executable, str(ROOT / script_rel)]
    print(f"\n>>> Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, env=env, cwd=str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="Reproduce SAE Feature Investigation results and report.")
    parser.add_argument(
        "--rebuild-dev",
        action="store_true",
        help="Re-run dev-only candidate screening and rewrite config/frozen_config.json and data/prompts.json.",
    )
    args = parser.parse_args()

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_sae_repro")

    if args.rebuild_dev:
        run_step("src/build_frozen_config.py", env)

    run_step("src/run_interventions.py", env)
    run_step("src/analyze_and_plot.py", env)
    run_step("src/build_report.py", env)
    print("\nReproduction complete! Artifacts updated in results/ and report/report.pdf.")


if __name__ == "__main__":
    main()
