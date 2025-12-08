# 02 - Paper Recreation (LaTeX)

## Overview

The `paper/` folder contains a complete LaTeX recreation of the LabMemo paper using the IEEE Conference format.

## What Was Done

### 1. Template Setup
- Used `ieeeconf.cls` (IEEE Conference document class)
- Used `IEEEtran.bst` (IEEE bibliography style)
- Both files are self-contained in `paper/`

### 2. Content Recreation
The following sections were recreated from the original paper:

| Section | Content |
|---------|---------|
| I | Introduction - AI Scientists, lifelong learning motivation |
| II | Related Work - Memory architectures, autonomous discovery, robotics |
| III | The LabMemo Framework - Instance vs. concept-based memory |
| IV | PS-Style Memory Abstraction - Memory entry schema |
| V | Memory Operations - Write and read mechanisms |
| VI | Architectural Integration - Planner, Selector, Verifier |
| VII | Experimental Validation - Neural operator results |
| VIII | Future Research Directions |
| IX | Conclusion |
| - | References (34 citations) |

### 3. Visual Elements

#### Table I
- "Validation of Concept-Level Memory Principles"
- Contains L-Concept and L-Forgetting results
- Placed in Section VII

#### Figures (Placeholders)
- **Figure 1**: L-Concept validation (4-panel)
- **Figure 2**: L-Forgetting validation (4-panel)
- Placeholders with detailed captions included
- Replace with actual figures when available

### 4. Formatting Fixes Applied
- Author block: Centered affiliation below authors (not footnote)
- Index Terms: Bold+italic "Index Terms" with regular text keywords
- References: Start on new page using `\vfill\eject\vfill\eject`

## File Structure

```
paper/
├── main.tex           # Main LaTeX source (357 lines)
├── main.pdf           # Compiled output (9 pages)
├── references.bib     # Bibliography (34 entries)
├── Makefile           # Build automation
├── README.md          # Paper-specific documentation
├── ieeeconf.cls       # IEEE Conference class
├── IEEEtran.bst       # IEEE bibliography style
├── figures/           # Place figure files here
│   └── .gitkeep
└── original/          # Reference materials
    ├── *.pdf          # Original paper
    ├── *.md           # Markdown version
    └── page*.png      # Page screenshots
```

## How to Compile

```bash
cd paper/

# Full compile (with bibliography)
make

# Or manually:
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

# Clean auxiliary files
make clean
```

## Adding Real Figures

1. Generate figures from experiment results (PNG or PDF)
2. Place in `paper/figures/`
3. Replace placeholder `\framebox` blocks in `main.tex` with:

```latex
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig1_l_concept.pdf}
\caption{L-Concept validation: ...}
\label{fig:lconcept}
\end{figure*}
```

## Known Issues

1. Some "Underfull hbox" warnings (cosmetic, doesn't affect output)
2. Page 7 may have slightly unbalanced columns (normal for conference papers)

## Dependencies

- TeX Live 2022 or later
- pdflatex
- bibtex

