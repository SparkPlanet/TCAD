ENGINE := lualatex
BIB := bibtex
PROJECT := poster
TEXINPUTS := .
TEX=env TEXINPUTS="$(TEXINPUTS):" $(ENGINE)

ENABLE_MINTED ?= 0
ifeq ($(ENABLE_MINTED), 1)
	TEXFLAGS := -shell-escape
endif

all:complete

fast:
	$(TEX) $(TEXFLAGS) $(PROJECT).tex

complete:
	@$(TEX) $(TEXFLAGS) $(PROJECT).tex
	@$(TEX) $(TEXFLAGS) $(PROJECT).tex
	@$(BIB) $(PROJECT)
	@$(TEX) $(TEXFLAGS) $(PROJECT).tex
	@$(TEX) $(TEXFLAGS) $(PROJECT).tex

clean:
	@$(RM) -r *.bbl *.aux *.blg *.log *.gz *.thm *.dvi *.out *.toc *.snm *.nav *.bcf *xml *.vrb _minted* *~