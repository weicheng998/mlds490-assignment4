#!/usr/bin/env bash
# report/part*.md -> report_src.md ; numbers from results/summary.json -> report.md -> report.pdf ; format check
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
cat report/part*.md > report/report_src.md
$PY report/build.py
(cd report && pandoc report.md -o report.pdf --pdf-engine=xelatex --resource-path=.:..)
$PY report/check_pdf.py report/report.pdf
echo "wrote report/report.pdf"
