#!/usr/bin/env bash
# Wait until this host's shards of the first sweep have finished, then start the same shards for more seeds.
# usage: bash scripts/chain_table.sh <old seeds tag e.g. 012> <new seeds e.g. 3,4> <nshard> <gpu:shard,...>
OLD=$1; NEW=$2; NSHARD=$3; LIST=$4
cd ~/mlds_a4
for gs in ${LIST//,/ }; do
  s=${gs##*:}
  until grep -q "done" logs/table_${OLD}_$s.out 2>/dev/null; do sleep 60; done
done
bash scripts/launch_table.sh $NEW $NSHARD $LIST
