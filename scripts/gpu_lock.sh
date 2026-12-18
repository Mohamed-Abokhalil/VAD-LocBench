#!/bin/bash
# FIFO GPU mutex: waiters register a ticket file; only the oldest ticket may take the lock (avoids starvation).
cd "$(dirname "$0")/.."
T=jobs/wait/$(date +%s%N)_$$
touch $T
until [ "jobs/wait/$(ls jobs/wait | sort | head -1)" = "$T" ] && mkdir jobs/gpu_lock 2>/dev/null; do sleep 15; done
rm -f $T
echo "$$ $(date) $*" > jobs/gpu_lock/owner
bash -c "$*"; rc=$?
rm -f jobs/gpu_lock/owner
rmdir jobs/gpu_lock
exit $rc
