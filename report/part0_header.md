---
title: "MLDS 490 Assignment 4: AutoML with a Genetic Algorithm and Bayesian Optimization"
author: "Weicheng · GitHub username: weicheng998"
date: "December 2026"
documentclass: article
classoption: letterpaper
papersize: letter
geometry: "letterpaper,left=1.02in,right=1.04in,top=1.03in,bottom=1.08in,footskip=0.45in"
fontsize: 12pt
numbersections: true
mainfont: Charter
colorlinks: true
linkcolor: "blue!50!black"
urlcolor: "blue!50!black"
header-includes:
  - \usepackage{booktabs}
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{caption}
  - \captionsetup{font=normalsize,labelfont=bf,skip=2pt}
  - \setlength{\parskip}{3pt}
  - \setlength{\parindent}{0pt}
  - \usepackage{titling}
  - \setlength{\droptitle}{-0.55in}
  - \pretitle{\begin{center}\Large\bfseries}
  - \posttitle{\end{center}\vspace{-0.3em}}
  - \preauthor{\begin{center}}
  - \postauthor{\end{center}\vspace{-0.5em}}
  - \predate{\begin{center}}
  - \postdate{\end{center}\vspace{-0.8em}}
  - \usepackage{titlesec}
  - \titlespacing*{\section}{0pt}{6pt}{2pt}
  - \titlespacing*{\subsection}{0pt}{4pt}{1pt}
  - |
    ```{=latex}
    \titleformat*{\section}{\large\bfseries}
    \titleformat*{\subsection}{\normalsize\bfseries}
    ```
  - \usepackage{microtype}
  - \microtypesetup{protrusion=false}
  - \setlength{\emergencystretch}{3em}
  - \usepackage{enumitem}
  - \setlist{nosep,leftmargin=1.2em}
  - \AtBeginEnvironment{longtable}{\small}
---

**GitHub username:** `weicheng998` · **Repository:** `mlds490-assignment4` · **Link:** <https://github.com/weicheng998/mlds490-assignment4>

**How to run** (all commands, what every test checks and its expected result are in `README.md`): build the data
with `python scripts/build_data.py`, then on a GPU node `python -m automl.search --method ga|bo --name <run>` (Parts 1
and 2), `python -m automl.sweep` (the full landscape), `python -m automl.final --mode final --B <B> --act <act>`
(final model and test F1), `python -m automl.validate --tests all`, `python -m automl.gputests` and
`python -m automl.replay` (validation), and `python -m automl.plot && bash report/build.sh` (figures, numbers,
this PDF). Training refuses to run without CUDA. Every number in this report is filled in from
`results/summary.json` by the build script, and every training run is logged in `results/`.
