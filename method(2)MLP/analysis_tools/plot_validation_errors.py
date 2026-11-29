"""Regenerate the validation confusion matrix with Python and a TeX/TikZ installation."""
import csv
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("Baseball", "Basketball", "Soccer")


def render():
    counts = Counter()
    with (ROOT / "results/validation_predictions.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            actual, predicted = row["label"], row["prediction"]
            if actual not in CLASSES or predicted not in CLASSES or row["split"] != "validation":
                raise ValueError("Expected a validation row with known actual and predicted labels.")
            counts[actual, predicted] += 1
    lines = [r"""\documentclass[border=6pt]{standalone}
\usepackage{tikz}
\usepackage[T1]{fontenc}
\begin{document}
\sffamily
\definecolor{ink}{HTML}{183D4D}
\definecolor{strong}{HTML}{195F76}
\begin{tikzpicture}[x=1.65cm,y=1.05cm,every node/.style={text=ink}]
\node[anchor=west,font=\large\bfseries] at (-1.24,4.28) {MLP validation confusion matrix};
\node[anchor=west,font=\small] at (-1.24,3.83) {Cell labels show count and percentage within the actual class.};
\node[font=\small\bfseries] at (1.5,3.32) {Predicted sport};
\node[rotate=90,font=\small\bfseries] at (-1.22,1.25) {Actual sport};"""]
    for j, label in enumerate(CLASSES):
        lines.append(rf"\node[font=\small] at ({j+.5},2.93) {{{label}}};")
    for i, actual in enumerate(CLASSES):
        y = 1.75 - i
        total = sum(counts[actual, predicted] for predicted in CLASSES)
        if not total:
            raise ValueError(f"No validation records for {actual}")
        lines.append(rf"\node[anchor=east,font=\small] at (-.07,{y+.5}) {{{actual}}};")
        for j, predicted in enumerate(CLASSES):
            count = counts[actual, predicted]
            percent = 100 * count / total
            text = "white" if percent > 60 else "ink"
            lines.extend([
                rf"\filldraw[fill=strong!{percent:.1f}!white,draw=white,line width=1pt]"
                rf" ({j},{y}) rectangle ({j+1},{y+1});",
                rf"\node[text={text},font=\Large\bfseries] at ({j+.5},{y+.64}) {{{count}}};",
                rf"\node[text={text},font=\small] at ({j+.5},{y+.27}) {{{percent:.1f}\%}};",
            ])
    lines.append(r"\end{tikzpicture}\end{document}")
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "matrix.tex"
        tex.write_text("\n".join(lines))
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", tex.name],
                       cwd=tmp, check=True)
        destination = ROOT / "figures/validation_errors.pdf"
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(tex.with_suffix(".pdf"), destination)


if __name__ == "__main__":
    render()
