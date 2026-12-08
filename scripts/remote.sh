#!/usr/bin/env bash
# Start a command detached (setsid + nohup) on deepdish<N> in ~/mlds_a4; arguments must not contain spaces.
# usage: scripts/remote.sh <host 1-5> <log name> <command> [args...]
N=$1; L=$2; shift 2
ssh kgh4513@mlds-deepdish$N.ads.northwestern.edu "cd ~/mlds_a4 && mkdir -p logs && (setsid nohup $* > logs/$L.out 2>&1 < /dev/null &) ; echo started on deepdish$N: $L"
