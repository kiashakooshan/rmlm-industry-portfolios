# Editable EQUI-EXT final proposal
The original V7.4 .tex was unavailable. This is an academic reconstruction from the supplied PDF: article, A4, 11 pt, 24 mm side margins, actual TeX Gyre Termes text font and Latin Modern Math, numbered equations, tables, figures and bibliography. No fonts bundled. `proposal.tex`, `references.tex`, `figures/` are complete. Build with `xelatex proposal.tex` twice (or `latexmk -xelatex proposal.tex`). Install TeX Live packages fontspec, unicode-math, tikz, booktabs, tabularx, geometry, caption, enumitem, hyperref and the named fonts. On systems with the PostScript font family named TeXGyreTermes, the source falls back to that exact family. Tables are embedded inline; `tables/` contains generated rows for audit. `build_tables_figures.py` regenerates figures and rows from the experimental package directory; update inline table rows if regenerating results. Academic typography is intentionally retained; the original source class/settings cannot be asserted identical.

## Final source
Compile in the extracted folder, with UTF-8 file names and contents.
```
xelatex -halt-on-error proposal.tex
xelatex -halt-on-error proposal.tex
xelatex -halt-on-error executive.tex
xelatex -halt-on-error executive.tex
```
The two resulting PDFs correspond to EQUI_EXT_Final_Proposal.pdf and EQUI_EXT_Executive_Summary.pdf. A standard full TeX Live installation with the two named fonts is sufficient. The charts are supplied as vector PDFs and the two schematic diagrams use TikZ. No external data or Python is needed for compiling. Page flow may vary slightly by TeX release.

Optional chart regeneration with pandas, numpy and matplotlib uses `python build_tables_figures.py path/to/final_repro` from the extracted reproducibility archive. It writes four older row files plus plots. The remaining two row files, bridge.tex and individual.tex, match the new retrospective analysis CSVs. All tables are embedded directly in proposal.tex. The reproduction package includes a row checker. Edited tables should be kept consistent with their data.
