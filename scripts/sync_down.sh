#!/usr/bin/env bash
# Pull results and logs from deepdish.
cd "$(dirname "$0")/.."
H=${DEEPDISH_HOST:-kgh4513@mlds-deepdish1.ads.northwestern.edu}
rsync -az "$H":~/mlds_a4/results/ results/
rsync -az "$H":~/mlds_a4/logs/ logs/
