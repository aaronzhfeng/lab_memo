#!/usr/bin/env python3
"""
Run all LabMemo experiments.

This script runs:
1. L-Concept: Wave speed identification from limited data
2. L-Forgetting: Catastrophic forgetting prevention via EWC
3. Ablations: FNO and Physics-informed baselines

Usage:
    python scripts/run_all.py
    python scripts/run_all.py --skip-ablations
"""

import argparse
import sys
import os
from pathlib import Path

# Add parent to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def run_experiment(name: str, script_name: str):
    """Run a single experiment script."""
    print("\n" + "=" * 70)
    print(f" {name}")
    print("=" * 70)
    
    script_path = Path(__file__).parent / script_name
    
    # Import and run
    import importlib.util
    spec = importlib.util.spec_from_file_location("experiment", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    
    return module.main()


def main():
    parser = argparse.ArgumentParser(description="Run all LabMemo experiments")
    parser.add_argument("--skip-l-concept", action="store_true", help="Skip L-Concept experiment")
    parser.add_argument("--skip-l-forgetting", action="store_true", help="Skip L-Forgetting experiment")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip ablation experiments")
    args = parser.parse_args()
    
    results = {}
    
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  LabMemo Experiments - Full Reproducibility Pipeline".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    
    # L-Concept
    if not args.skip_l_concept:
        results['l_concept'] = run_experiment(
            "EXPERIMENT 1: L-Concept (Wave Speed Identification)",
            "run_l_concept.py"
        )
    
    # L-Forgetting
    if not args.skip_l_forgetting:
        results['l_forgetting'] = run_experiment(
            "EXPERIMENT 2: L-Forgetting (Catastrophic Forgetting Prevention)",
            "run_l_forgetting.py"
        )
    
    # Ablations
    if not args.skip_ablations:
        results['ablations'] = run_experiment(
            "EXPERIMENT 3: Ablations (FNO + Physics-Informed)",
            "run_ablations.py"
        )
    
    # Final summary
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  FINAL SUMMARY".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    
    print("\nAll experiments completed!")
    print("\nResults saved to:")
    print("  - experiments/results/l_concept/")
    print("  - experiments/results/l_forgetting/")
    print("  - experiments/results/ablations/")
    
    print("\nKey metrics to verify:")
    print("  ✓ L-Concept interpolation error < 5% (target: ~4.01%)")
    print("  ✓ L-Forgetting (EWC) average accuracy ≥ 85% (target: ~87%)")
    print("  ✓ L-Forgetting (EWC) forgetting rate < 5% (target: ~0.1%)")
    print("  ✓ Ablations show MLP outperforms FNO and Physics-informed")
    
    return results


if __name__ == '__main__':
    main()

