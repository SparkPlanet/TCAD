ENGINE := pdflatex
BIB := bibtex
PROJECT := main

all:
	$(ENGINE) $(PROJECT).tex
	$(BIB)    $(PROJECT)
	$(ENGINE) $(PROJECT).tex
	$(ENGINE) $(PROJECT).tex

fast:
	$(ENGINE) $(PROJECT).tex

clean:
	rm -f *.log *.aux *.blg *.bbl *.out *.fls *.fdb_latexmk *.synctex.gz
