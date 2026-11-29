"""Rebuild the locked MLP learning curves using pandas and PGFPlots."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import pandas as pd


def learning_curves(folder, history, selected_folds):
    """Plot both optimization criteria for a fold chosen by its median selected epoch."""
    middle = selected_folds.sort_values(["best_epoch", "fold"]).iloc[len(selected_folds) // 2]
    trace = history[history.fold.eq(middle.fold)].sort_values("epoch")
    epoch = int(middle.best_epoch)
    selected = trace.set_index("epoch").loc[epoch]
    with tempfile.TemporaryDirectory() as path:
        tmp = Path(path)
        trace.to_csv(tmp / "curve.dat", sep=" ", index=False,
                     columns=["epoch", "train_nll", "stop_nll", "train_accuracy", "stop_accuracy"])
        panels = []
        for metric, ylabel, bounds in [("nll", "Negative log-likelihood", "ymin=0,"),
                                       ("accuracy", "Accuracy", "ymin=0,ymax=1.02,")]:
            panels.append(r"""
\nextgroupplot[ylabel={@Y@},@BOUNDS@]
\addplot[teal!80!black,thick] table[x=epoch,y=train_@M@] {curve.dat};
\addlegendentry{Update training}
\addplot[orange!80!black,thick,dashed] table[x=epoch,y=stop_@M@] {curve.dat};
\addlegendentry{Inner stopping}
\addplot[black,only marks,mark=*,mark size=2pt] coordinates {(@E@,@VAL@)};
\addlegendentry{Selected epoch}
""".replace("@Y@", ylabel).replace("@BOUNDS@", bounds).replace("@M@", metric)
                          .replace("@E@", str(epoch)).replace("@VAL@", str(selected[f"stop_{metric}"])))
        tex = r"""\documentclass[tikz,border=5pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.7cm},
width=7.5cm,height=5.6cm,scale only axis,xlabel={Epoch},xmin=1,
label style={font=\sffamily\small},tick label style={font=\sffamily\footnotesize},
legend style={font=\sffamily\scriptsize,draw=none,at={(0.5,-0.30)},anchor=north,legend columns=3},
axis line style={black!60},ymajorgrids,grid style={black!12}]
""" + "".join(panels) + r"\end{groupplot}\end{tikzpicture}\end{document}"
        (tmp / "curves.tex").write_text(tex)
        subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "curves.tex"],
                       cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        (folder / "figures").mkdir(exist_ok=True)
        shutil.copyfile(tmp / "curves.pdf", folder / "figures" / "mlp_learning_curves.pdf")
    return int(middle.fold), epoch, selected, trace.iloc[-1]

if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1]
    lock = json.loads((folder / "mlp_config.json").read_text())
    folds = pd.read_csv(folder / "results/folds.csv")
    history = pd.read_csv(folder / "training_history.csv")
    def selected(rows):
        return rows.loc[rows.id.eq(lock["id"]) & rows.seed.eq(lock["seed"])]
    learning_curves(folder, selected(history), selected(folds))
