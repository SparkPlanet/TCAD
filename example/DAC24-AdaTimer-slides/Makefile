ENGINE := pdflatex
BIB := biber

PROJECT := DAC24-AdaTimer-slides

all:
	@$(ENGINE) $(PROJECT).tex
	@$(BIB)    $(PROJECT)
	@$(BIB)    $(PROJECT)
	@$(ENGINE) $(PROJECT).tex
	@$(ENGINE) $(PROJECT).tex

fast:
	@$(ENGINE) $(PROJECT).tex

clean:
	@$(RM) *.aux *.blg *.log *.gz *.bbl *.toc *.nav *.snm *.out *.dat *.fdb_latexmk *.fls *.bcf *.xml *-blx.bib
