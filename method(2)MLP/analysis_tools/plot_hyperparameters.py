"""Plot the 24 initial MLP configurations with pandas, pdflatex and PGFPlots.

results/cv_results.csv supplies width, L2, learning rate and pooled OOF accuracy.
results/folds.csv supplies the fitting and held-out accuracy of each outer fold.
From any directory, run python3 /path/to/analysis_tools/plot_hyperparameters.py.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WIDTH_STYLES = {
    16: "bluecurve,solid,mark=*",
    32: "orange,dashed,mark=square*",
    64: "purplecurve,dashdotted,mark=triangle*",
}


def read_grid(folder):
    cv = pd.read_csv(folder / "cv_results.csv")
    folds = pd.read_csv(folder / "folds.csv")
    grid = cv.loc[cv.stage.eq("grid") & cv.seed.eq(42)].copy()
    if (len(grid) != 24 or grid.duplicated(["width", "l2", "lr"]).any()
            or not (grid.view.eq("mlp") & grid.representation.eq("all") & grid.cap.eq(100)).all()):
        raise ValueError("Expected the initial 24 distinct seed-42 binary all-text configurations.")
    stats = folds.merge(grid[["id", "seed"]], on=["id", "seed"], validate="many_to_one")
    if stats.duplicated(["id", "fold"]).any() or not stats.groupby("id").size().eq(5).all():
        raise ValueError("Expected five distinct outer folds per configuration.")
    stats["gap_pp"] = 100 * (stats.fit_accuracy - stats.accuracy)
    stats["heldout_correct"] = stats.accuracy * stats.eval_rows
    grouped = stats.groupby("id")
    grid = grid.join(grouped.gap_pp.mean(), on="id", validate="one_to_one")
    pooled = grouped.heldout_correct.sum() / grouped.eval_rows.sum()
    np.testing.assert_allclose(grid.accuracy, grid.id.map(pooled), rtol=1e-10)
    grid["oof_pct"] = 100 * grid.accuracy
    return grid


def panels(grid):
    output = []
    for measure in ("oof_pct", "gap_pp"):
        for rate in sorted(grid.lr.unique()):
            if measure == "oof_pct":
                axis = rf"title={{Learning rate {rate:g}}},ymin=87.8,ymax=92.1,ytick={{88,89,90,91,92}},xticklabel=\empty"
                y_label = "Pooled OOF accuracy (\\%)"
            else:
                axis = r"ymin=0,ymax=9.2,ytick={0,2,4,6,8},xlabel={L2 coefficient $\lambda$}"
                y_label = "Training--held-out gap (pp)"
            if rate == grid.lr.min():
                axis += ",ylabel={" + y_label + "}"
            output.append(r"\nextgroupplot[" + axis + "]")
            for width, style in WIDTH_STYLES.items():
                subset = grid[grid.lr.eq(rate) & grid.width.eq(width)].sort_values("l2")
                points = " ".join(f"({np.log10(l2):.0f},{y:.6f})" for l2, y in zip(subset.l2, subset[measure]))
                output.append(r"\addplot[" + style + "] coordinates {" + points + "};")
    return "\n".join(output)


def draw(grid, destination):
    source = r"""\documentclass[tikz,border=7pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\definecolor{bluecurve}{HTML}{007889}
\definecolor{orange}{HTML}{B85412}
\definecolor{purplecurve}{HTML}{5D5297}
\begin{document}
\begin{tikzpicture}[font=\sffamily]
\begin{groupplot}[group style={group size=2 by 2,horizontal sep=1.05cm,vertical sep=0.82cm},
width=6.6cm,height=3.15cm,scale only axis,
xmin=-4.15,xmax=-0.85,xtick={-4,-3,-2,-1},xticklabels={$10^{-4}$,$10^{-3}$,$10^{-2}$,$10^{-1}$},
tick align=outside,axis lines=left,axis line style={black!45},major grid style={black!12},
ymajorgrids,tick label style={font=\sffamily\footnotesize},label style={font=\sffamily\small},
title style={font=\sffamily\bfseries\small},every axis plot/.append style={line width=1pt,mark size=2.2pt}]
@PANELS@
\end{groupplot}
\node[anchor=south west,inner sep=0,font=\sffamily\bfseries\large] at ([yshift=1.38cm]group c1r1.north west)
  {Hidden width and L2 regularization};
\node[anchor=west,inner sep=0,font=\sffamily\small] at ([yshift=0.97cm]group c1r1.north west)
  {Initial binary all-text grid \enspace$\cdot$\enspace Seed 42 \enspace$\cdot$\enspace Five respondent-grouped folds};
\coordinate (leg) at ([yshift=-1.15cm]group c1r2.south west);
\node[anchor=west,inner sep=0,font=\sffamily\small] at (leg) {Hidden units};
@LEGEND@
\node[anchor=north west,inner sep=0,font=\sffamily\footnotesize,align=left] at ([yshift=-0.40cm]leg)
  {Top: all 522 held-out predictions pooled across folds. Bottom: mean of the five fold-specific fitting minus held-out\\
   accuracy differences, in percentage points. Each line connects the four evaluated L2 settings.};
\end{tikzpicture}
\end{document}
"""
    legend = []
    for x, (width, style) in zip((2.3, 4.2, 6.1), WIDTH_STYLES.items()):
        legend.append(rf"\draw[{style},line width=1pt] plot[mark indices={{2}}] coordinates "
                      rf"{{([xshift={x}cm]leg) ([xshift={x+0.3}cm]leg) ([xshift={x+0.6}cm]leg)}};")
        legend.append(rf"\node[anchor=west,font=\sffamily\small] at ([xshift={x+0.65}cm]leg) {{{width}}};")
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        (work / "plot.tex").write_text(source.replace("@PANELS@", panels(grid)).replace("@LEGEND@", "\n".join(legend)))
        proc = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "plot.tex"],
                              cwd=work, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(proc.stdout[-3000:])
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "plot.pdf", destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "hyperparameter_comparisons.pdf")
    args = parser.parse_args()
    draw(read_grid(args.results), args.output)
