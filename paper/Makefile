# Makefile for LabMemo Paper
# IEEE Conference Format

MAIN = main
LATEX = pdflatex
BIBTEX = bibtex

# Directories
FIGDIR = figures

.PHONY: all clean distclean figures

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex references.bib $(wildcard $(FIGDIR)/*.pdf) $(wildcard $(FIGDIR)/*.png)
	$(LATEX) $(MAIN)
	$(BIBTEX) $(MAIN)
	$(LATEX) $(MAIN)
	$(LATEX) $(MAIN)

# Quick compile (no bibliography update)
quick:
	$(LATEX) $(MAIN)

# Clean auxiliary files
clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot *.fls *.fdb_latexmk *.synctex.gz

# Clean everything including PDF
distclean: clean
	rm -f $(MAIN).pdf

# Show paper structure
info:
	@echo "LabMemo Paper - IEEE Conference Format"
	@echo "======================================"
	@echo "Main file:    $(MAIN).tex"
	@echo "Bibliography: references.bib"
	@echo "Figures:      $(FIGDIR)/"
	@echo "Original:     original/"
	@echo ""
	@echo "Commands:"
	@echo "  make        - Full compile (with bibliography)"
	@echo "  make quick  - Quick compile (no bibliography)"
	@echo "  make clean  - Remove auxiliary files"
	@echo "  make distclean - Remove all generated files"
