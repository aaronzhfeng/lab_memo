#!/usr/bin/env python3
"""
Generate ALL plots for LabMemo experiments.

This script runs both plotting scripts:
1. Paper figures (reproduction) - Figure 1 & 2 + Table I
2. Extended analysis - Training curves, error analysis, etc.

Usage:
    python scripts/plot_all.py
    python scripts/plot_all.py --paper-only
    python scripts/plot_all.py --extended-only
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Generate all LabMemo plots")
    parser.add_argument('--paper-only', action='store_true', help='Only generate paper figures')
    parser.add_argument('--extended-only', action='store_true', help='Only generate extended analysis')
    parser.add_argument('--results-dir', type=str, default='results', help='Results directory')
    args = parser.parse_args()
    
    scripts_dir = Path(__file__).parent
    
    print("=" * 60)
    print("LabMemo Plot Generation")
    print("=" * 60)
    print()
    
    if not args.extended_only:
        print("📊 Generating Paper Figures...")
        print("-" * 40)
        result = subprocess.run(
            [sys.executable, str(scripts_dir / 'plot_paper_figures.py'), 
             '--results-dir', args.results_dir],
            cwd=scripts_dir.parent
        )
        if result.returncode != 0:
            print("⚠ Paper figure generation had issues")
        print()
    
    if not args.paper_only:
        print("📈 Generating Extended Analysis...")
        print("-" * 40)
        result = subprocess.run(
            [sys.executable, str(scripts_dir / 'plot_extended_analysis.py'),
             '--results-dir', args.results_dir],
            cwd=scripts_dir.parent
        )
        if result.returncode != 0:
            print("⚠ Extended analysis generation had issues")
        print()
    
    print("=" * 60)
    print("✅ Plot generation complete!")
    print("=" * 60)
    print()
    print("Output directories:")
    print("  Paper figures:     figures/paper/")
    print("  Extended analysis: figures/extended/")
    print()
    print("For LaTeX inclusion:")
    print(r"  \includegraphics[width=\textwidth]{figures/paper/fig1_l_concept.pdf}")
    print(r"  \includegraphics[width=\textwidth]{figures/paper/fig2_l_forgetting.pdf}")


if __name__ == '__main__':
    main()

