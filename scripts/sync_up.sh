#!/usr/bin/env bash
# Push code and data to deepdish (shared NFS home, so one host is enough). Never touches remote results/ or logs/.
cd "$(dirname "$0")/.."
H=${DEEPDISH_HOST:-kgh4513@mlds-deepdish1.ads.northwestern.edu}
rsync -az --exclude .venv --exclude .git --exclude results --exclude logs --exclude __pycache__ \
  --exclude report --exclude '*.pdf' --exclude .DS_Store ./ "$H":~/mlds_a4/
