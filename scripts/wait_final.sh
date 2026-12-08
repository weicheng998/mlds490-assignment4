#!/usr/bin/env bash
# Wait until seeds 0,1,2 of the config are in the landscape logs, then run the final training (+ test F1).
# usage: CUDA_VISIBLE_DEVICES=3 RULE=epochs bash scripts/wait_final.sh <B> <act> <name>
B=$1; A=$2; N=$3
cd ~/mlds_a4
until [ "$(grep -h "\"B\": $B, \"B_eff\": $B, \"act\": \"$A\", \"seed\": [012]," results/evals/table_*.jsonl | wc -l)" -ge 3 ]; do sleep 30; done
bash scripts/final_runs.sh $B $A $N final
