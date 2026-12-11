#!/usr/bin/env bash
# Start landscape-sweep shards on THIS host. usage: bash scripts/launch_table.sh <seeds> <nshard> <gpu:shard,...>
# e.g. bash scripts/launch_table.sh 0,1,2 22 0:0,0:1,2:2,2:3
SEEDS=$1; NSHARD=$2; LIST=$3
PY=${PY:-$HOME/.conda/envs/myenv/bin/python}
cd "$(dirname "$0")/.." && mkdir -p logs
H=$(hostname | cut -d. -f1)
for gs in ${LIST//,/ }; do
  g=${gs%%:*}; s=${gs##*:}
  CUDA_VISIBLE_DEVICES=$g setsid nohup $PY -m automl.sweep --seeds $SEEDS --shard $s --nshard $NSHARD --name ${H}_$s \
    > logs/table_${SEEDS//,/}_$s.out 2>&1 < /dev/null &
  echo "started shard $s on $H gpu $g"
done
