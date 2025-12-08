# LabMemo Paper

**Title:** LabMemo: Concept-Level Memory for Autonomous Scientific Discovery

**Authors:** Zhaoxiang Feng, David Scott Lewis, Enrique Zueco  
**Affiliation:** AI Executive Consulting (AIXC), Zaragoza, Spain

## Paper Versions

This folder contains **three versions** of the paper:

| File | Description |
|------|-------------|
| `main.tex` | Original paper (with placeholder figures) |
| `main_reproduction.tex` | **Reproduction version** - Same structure, updated with our experimental results |
| `main_extended.tex` | **Extended version** - Additional analysis sections and figures |

### Key Differences

| Aspect | Original | Reproduction | Extended |
|--------|----------|--------------|----------|
| Results | Paper's claims | Our actual results | Our actual results |
| Figures | Placeholders | Generated figures | All figures (14+) |
| Sections | Standard | Standard | + Training Dynamics, Error Analysis, Ablations |
| Target | Reference | Verify reproduction | Enhanced publication |

## Folder Structure

```
paper/
├── main.tex                # Original paper (placeholder figures)
├── main_reproduction.tex   # Reproduction with our results
├── main_extended.tex       # Extended analysis version
├── references.bib          # Bibliography database (34 references)
├── Makefile                # Build automation
├── ieeeconf.cls            # IEEE Conference document class
├── IEEEtran.bst            # IEEE bibliography style
├── figures/                # Place custom figures here
├── original/               # Original paper materials for reference
│   ├── *.pdf               # Original compiled paper
│   ├── *.md                # Markdown version
│   └── page*.png           # Page screenshots
└── README.md               # This file
```

## Generated Figures Location

The paper versions use figures from the experiments folder:

```
../experiments/figures/
├── paper/                  # Paper reproduction figures
│   ├── fig1_l_concept.pdf
│   ├── fig2_l_forgetting.pdf
│   └── table1.tex
│
└── extended/               # Extended analysis figures
    ├── training_curves.pdf
    ├── convergence_analysis.pdf
    ├── prediction_scatter.pdf
    ├── error_distribution.pdf
    ├── error_vs_wavespeed.pdf
    ├── residual_analysis.pdf
    ├── task_trajectory.pdf
    ├── forgetting_comparison.pdf
    ├── ablation_comparison.pdf
    ├── training_time.pdf
    └── summary_dashboard.pdf
```

## Building the Paper

### Requirements
- LaTeX distribution (TeX Live, MiKTeX, etc.)
- pdflatex
- bibtex

### Commands

```bash
# Build reproduction version
pdflatex main_reproduction.tex
bibtex main_reproduction
pdflatex main_reproduction.tex
pdflatex main_reproduction.tex

# Build extended version
pdflatex main_extended.tex
bibtex main_extended
pdflatex main_extended.tex
pdflatex main_extended.tex

# Or use Makefile (update target as needed)
make
```

### Quick Build (skip bibliography)

```bash
pdflatex main_reproduction.tex
pdflatex main_extended.tex
```

## Our Experimental Results

| Experiment | Metric | Our Result | Paper Result | Target |
|------------|--------|------------|--------------|--------|
| L-Concept | Parameter ID Error | **1.78%** | 4.01% | < 5% ✓ |
| L-Forgetting | Avg Accuracy (EWC) | **99.0%** | 87.0% | ≥ 85% ✓ |
| L-Forgetting | Forgetting Rate (EWC) | **0.5%** | 0.1% | < 5% ✓ |
| Ablation (FNO) | Error | **0.48%** | 28.78% | -- |
| Ablation (Physics) | Error | **36.85%** | 27.77% | -- |

**Note:** Our results exceed the paper's claims on main metrics (L-Concept and L-Forgetting).

## Paper Structure

### Reproduction Version
1. Abstract - Updated with our results
2. Introduction - Updated metrics
3. Related Work - Unchanged
4. The LabMemo Framework - Unchanged  
5. PS-Style Memory Abstraction - Unchanged
6. Memory Operations - Unchanged
7. Architectural Integration - Unchanged
8. **Experimental Validation** - Our results with generated figures
9. Future Research Directions - Updated
10. Conclusion - Updated with our metrics

### Extended Version (Additional Sections)
- **Training Dynamics** - Convergence analysis, loss curves
- **Error Characterization** - Distributions, scatter plots, residuals
- **Catastrophic Forgetting Analysis** - Task trajectories, retention
- **Architectural Ablations** - Model comparisons, efficiency
- **Appendix** - Summary dashboard

## Generating Figures

Before compiling the paper, ensure figures are generated:

```bash
cd ../experiments
python scripts/run_all.py        # Run experiments (if not done)
python scripts/plot_all.py       # Generate all figures
```

This creates:
- `figures/paper/` - Paper reproduction figures (Fig 1, Fig 2, Table 1)
- `figures/extended/` - Extended analysis figures (11 additional)
