ENGINE := lualatex -shell-escape
BIB := bibtex

PROJECT := poster

all:
	$(ENGINE) $(PROJECT).tex
	$(BIB)    $(PROJECT)
	$(BIB)    $(PROJECT)
	$(ENGINE) $(PROJECT).tex
	$(ENGINE) $(PROJECT).tex

fast:
	$(ENGINE) $(PROJECT).tex

clean:
	rm -rf *.out *.bbl *.aux *.log *.blg \
		*.log *.gz *.thm *.ps *.dvi *.dat \
		doc/*-diff.tex *.fls *.fdb_latexmk \
		*.xdv *.snm *.toc *.nav
