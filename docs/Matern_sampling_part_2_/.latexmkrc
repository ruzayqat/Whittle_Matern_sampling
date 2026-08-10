# Force latexmk to continue despite pdflatex errors (e.g. undefined citations on first pass).
# Without this, latexmk stops after the first pdflatex run and never runs bibtex.
$force_mode = 1;

# Use nonstopmode so compilation doesn't hang on errors
$pdflatex = 'pdflatex -interaction=nonstopmode -synctex=1 %O %S';

# Clean up aux files but keep the PDF
$clean_ext = 'aux bbl blg log out fls fdb_latexmk synctex.gz toc';
