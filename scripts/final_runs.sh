#!/usr/bin/env bash
# Rule check (validation only) then final training on train+val + test F1, for one chosen config.
# usage: CUDA_VISIBLE_DEVICES=0 bash scripts/final_runs.sh <B> <act> <name> [rule|final|both]
B=$1; A=$2; N=$3; WHAT=${4:-both}
PY=${PY:-$HOME/.conda/envs/myenv/bin/python}
cd ~/mlds_a4
if [ "$WHAT" != final ]; then $PY -m automl.final --mode rule --B $B --act $A --seeds 0,1,2,3,4; fi
if [ "$WHAT" != rule ]; then $PY -m automl.final --mode final --B $B --act $A --seeds 0,1,2,3,4 --name $N --rule ${RULE:-steps}; fi
