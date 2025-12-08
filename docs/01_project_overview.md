# 01 - Project Overview

## LabMemo: Concept-Level Memory for Autonomous Scientific Discovery

### What This Repository Contains

This repository contains:
1. **Paper Source** (`paper/`) - LaTeX recreation of the LabMemo research paper
2. **Experiments** (`experiments/`) - Code to reproduce the paper's neural operator experiments
3. **Documentation** (`docs/`) - This documentation

### The Research

**LabMemo** is a concept-level memory framework for autonomous scientific agents ("AI Scientists"). Key contributions:

- **Problem**: AI Scientists need lifelong learning but pre-trained model parameters can't store new discoveries
- **Solution**: Store abstract, reusable "concepts" (not raw data) in an external memory
- **Format**: Program Synthesis-style abstraction with typed inputs/outputs
- **Architecture**: Planner + Memory Selector + Verifier

### Experimental Validation

The paper validates two core claims:

| Experiment | Claim | Result |
|------------|-------|--------|
| **L-Concept** | Concept-level abstraction enables sample-efficient learning | 4.01% error from 50 samples |
| **L-Forgetting** | Additive memory prevents catastrophic forgetting | 87% accuracy retained |

### Repository Structure

```
lab_memo/
├── docs/                    # Documentation (you are here)
├── paper/                   # LaTeX paper source
│   ├── main.tex            # Main document
│   ├── main.pdf            # Compiled paper
│   ├── references.bib      # 34 references
│   └── figures/            # Figure files (placeholder)
│
├── experiments/             # Reproducibility code
│   ├── src/                # Source modules
│   ├── scripts/            # Run scripts
│   ├── configs/            # Hyperparameters
│   └── results/            # Output (gitignored)
│
├── reproducibility_plan.md  # Detailed reproduction guide
└── cursorrules.txt         # Project conventions
```

### Authors

- Zhaoxiang Feng
- David Scott Lewis  
- Enrique Zueco

AI Executive Consulting (AIXC), Zaragoza, Spain

### Date

December 2025

