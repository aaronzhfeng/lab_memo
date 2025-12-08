# LabMemo Paper

**Title:** LabMemo: Concept-Level Memory for Autonomous Scientific Discovery

**Authors:** Zhaoxiang Feng, David Scott Lewis, Enrique Zueco  
**Affiliation:** AI Executive Consulting (AIXC), Zaragoza, Spain

## Folder Structure

```
paper/
├── main.tex          # Main LaTeX source file
├── references.bib    # Bibliography database (34 references)
├── Makefile          # Build automation
├── ieeeconf.cls      # IEEE Conference document class
├── IEEEtran.bst      # IEEE bibliography style
├── figures/          # Figure files (PDF/PNG) - add your figures here
├── original/         # Original paper materials for reference
│   ├── *.pdf         # Original compiled paper
│   ├── *.md          # Markdown version
│   └── page*.png     # Page screenshots
└── main.pdf          # Compiled output
```

## Building the Paper

### Requirements
- LaTeX distribution (TeX Live, MiKTeX, etc.)
- pdflatex
- bibtex

### Commands

```bash
# Full compile (with bibliography)
make

# Quick compile (skip bibliography)
make quick

# Clean auxiliary files
make clean

# Remove all generated files
make distclean

# Show help
make info
```

### Manual Compilation

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Adding Figures

1. Place figure files (PDF or PNG) in the `figures/` directory
2. Include in LaTeX using:
   ```latex
   \includegraphics[width=\columnwidth]{figures/your_figure.pdf}
   ```

## Paper Structure

1. **Abstract** - Overview of LabMemo framework
2. **Introduction** - AI Scientists and lifelong learning
3. **Related Work** - Memory architectures, autonomous discovery, robotics
4. **The LabMemo Framework** - Instance vs. concept-based memory
5. **PS-Style Memory Abstraction** - Memory entry schema
6. **Memory Operations** - Write and read mechanisms
7. **Architectural Integration** - Planner, Selector, Verifier
8. **Experimental Validation** - Neural operator learning results
9. **Future Research Directions**
10. **Conclusion**
11. **References** (34 citations)

## Key Results

| Experiment | Metric | Result | Target |
|------------|--------|--------|--------|
| L-Concept | Parameter ID Error | 4.01% | < 5% ✓ |
| L-Forgetting | Avg Accuracy (EWC) | 87.0% | ≥ 85% ✓ |
| L-Forgetting | Forgetting Rate | 0.1% | < 5% ✓ |

