#!/usr/bin/env python3
"""
Run all LabMemo experiments with comprehensive logging.

This script runs:
1. L-Concept: Wave speed identification from limited data
2. L-Forgetting: Catastrophic forgetting prevention via EWC
3. Ablations: FNO and Physics-informed baselines

All experiments save comprehensive results including:
- Training history (loss curves per epoch)
- Model checkpoints
- Predictions and targets
- Config snapshots
- JSON summaries with all metrics

Usage:
    python scripts/run_all.py
    python scripts/run_all.py --skip-ablations
    python scripts/run_all.py --no-timestamp  # Overwrite previous results
"""

import argparse
import sys
import os
from pathlib import Path
from datetime import datetime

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
    parser = argparse.ArgumentParser(description="Run all LabMemo experiments with comprehensive logging")
    parser.add_argument("--skip-l-concept", action="store_true", help="Skip L-Concept experiment")
    parser.add_argument("--skip-l-forgetting", action="store_true", help="Skip L-Forgetting experiment")
    parser.add_argument("--skip-ablations", action="store_true", help="Skip ablation experiments")
    args = parser.parse_args()
    
    start_time = datetime.now()
    results = {}
    exp_dirs = []
    
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  LabMemo Experiments - Full Reproducibility Pipeline".center(68) + "#")
    print("#" + "  With Comprehensive Logging".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    print(f"\nStarted at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # L-Concept
    if not args.skip_l_concept:
        result = run_experiment(
            "EXPERIMENT 1: L-Concept (Wave Speed Identification)",
            "run_l_concept.py"
        )
        results['l_concept'] = result
        if 'exp_dir' in result:
            exp_dirs.append(('L-Concept', result['exp_dir']))
    
    # L-Forgetting
    if not args.skip_l_forgetting:
        result = run_experiment(
            "EXPERIMENT 2: L-Forgetting (Catastrophic Forgetting Prevention)",
            "run_l_forgetting.py"
        )
        results['l_forgetting'] = result
        if 'exp_dir' in result:
            exp_dirs.append(('L-Forgetting', result['exp_dir']))
    
    # Ablations
    if not args.skip_ablations:
        result = run_experiment(
            "EXPERIMENT 3: Ablations (FNO + Physics-Informed)",
            "run_ablations.py"
        )
        results['ablations'] = result
        if 'exp_dir' in result:
            exp_dirs.append(('Ablations', result['exp_dir']))
    
    # Final summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "#" * 70)
    print("#" + " " * 68 + "#")
    print("#" + "  FINAL SUMMARY".center(68) + "#")
    print("#" + " " * 68 + "#")
    print("#" * 70)
    
    print(f"\n⏱️  Total duration: {duration:.1f}s ({duration/60:.1f} minutes)")
    print(f"📅 Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n📁 Results saved to:")
    for name, exp_dir in exp_dirs:
        print(f"   - {name}: {exp_dir}")
    
    print("\n📊 Each experiment directory contains:")
    print("   - summary.json       : Human-readable results summary")
    print("   - config.yaml        : Configuration snapshot")
    print("   - *_history.json     : Training loss curves")
    print("   - checkpoints/       : Model weights (.pt files)")
    print("   - predictions/       : Raw predictions & targets (.npz)")
    print("   - results.npz        : Flat metrics for backward compatibility")
    
    print("\n✅ Key metrics to verify:")
    if 'l_concept' in results:
        interp_err = results['l_concept']['interp']['mean_rel_error_pct']
        status = '✓ PASS' if interp_err < 5 else '✗ FAIL'
        print(f"   L-Concept interpolation error: {interp_err:.2f}% (target: < 5%) {status}")
    
    if 'l_forgetting' in results:
        ewc_avg = results['l_forgetting']['ewc']['avg_accuracy']
        ewc_forg = results['l_forgetting']['ewc']['forgetting_A']
        avg_status = '✓ PASS' if ewc_avg >= 0.85 else '✗ FAIL'
        forg_status = '✓ PASS' if ewc_forg < 0.05 else '✗ FAIL'
        print(f"   L-Forgetting (EWC) avg accuracy: {ewc_avg*100:.1f}% (target: ≥ 85%) {avg_status}")
        print(f"   L-Forgetting (EWC) forgetting: {ewc_forg*100:.1f}% (target: < 5%) {forg_status}")
    
    if 'ablations' in results:
        fno_err = results['ablations']['fno']['mean_rel_error_pct']
        phys_err = results['ablations']['physics']['mean_rel_error_pct']
        print(f"   Ablations: FNO {fno_err:.1f}%, Physics {phys_err:.1f}% (should be >> MLP's ~4%)")
    
    print("\n💡 To load results programmatically:")
    print("   from src.utils.logging import load_experiment")
    print("   results = load_experiment('results/l_concept/latest')")
    
    return results


if __name__ == '__main__':
    main()
