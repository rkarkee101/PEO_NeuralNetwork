# NeurIPS 2024 (anonymous) paper source

This folder contains the LaTeX source in official NeurIPS format.

**Important:** the official `neurips_2024.sty` file is **not included** here.
Download it from the NeurIPS author kit and place it next to `main.tex`:

- `paper/neurips2024/neurips_2024.sty`

Then compile:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
