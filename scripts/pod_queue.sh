#!/usr/bin/env bash
# Helper for unattended runs on the pod. Source it from a queue script:
#   source scripts/pod_queue.sh
#   job NAME  command ...
# - A job that has finished successfully is skipped when the queue is started again.
# - A failed job is recorded and the queue goes on with the next one.
# - Status goes to $RESULTS/_queue/status.txt and a per-job log to $RESULTS/_queue/NAME.log.
# - At the end, finish_queue tries to stop the pod so it does not idle.

RESULTS="${RESULTS:-/workspace/results}"
QDIR="$RESULTS/_queue"
mkdir -p "$QDIR"

job () {
  local name="$1"; shift
  if [ -f "$QDIR/$name.done" ]; then
    echo "$(date '+%F %T') SKIP   $name (already done)" | tee -a "$QDIR/status.txt"
    return 0
  fi
  echo "$(date '+%F %T') START  $name" | tee -a "$QDIR/status.txt"
  if "$@" >> "$QDIR/$name.log" 2>&1; then
    touch "$QDIR/$name.done"
    echo "$(date '+%F %T') DONE   $name" | tee -a "$QDIR/status.txt"
  else
    echo "$(date '+%F %T') FAILED $name (see $QDIR/$name.log)" | tee -a "$QDIR/status.txt"
  fi
}

finish_queue () {
  echo "$(date '+%F %T') QUEUE FINISHED" | tee -a "$QDIR/status.txt"
  if command -v runpodctl >/dev/null 2>&1 && [ -n "$RUNPOD_POD_ID" ]; then
    echo "stopping pod $RUNPOD_POD_ID" | tee -a "$QDIR/status.txt"
    runpodctl stop pod "$RUNPOD_POD_ID"
  else
    echo "runpodctl or RUNPOD_POD_ID not available: stop the pod by hand" | tee -a "$QDIR/status.txt"
  fi
}

# search NAME SEED [extra --set arguments...]
search () {
  local name="$1" seed="$2"; shift 2
  python train_search.py --name "$name" --seed "$seed" --set run.out_root="$RESULTS" "$@"
}

# retrain NAME GENOTYPE_FILE SEED [extra --set arguments...]
retrain () {
  local name="$1" geno="$2" seed="$3"; shift 3
  python train_final.py --name "$name" --genotype_file "$geno" --seed "$seed" --set run.out_root="$RESULTS" "$@"
}

# several queues may run at once: only the last one to finish stops the pod
finish_queue () {
  echo "$(date '+%F %T') QUEUE FINISHED" | tee -a "$QDIR/status.txt"
  if [ "$(pgrep -fc 'queue_dp2_arms.sh')" -gt 1 ]; then
    echo "another queue is still running, pod not stopped" | tee -a "$QDIR/status.txt"; return
  fi
  if command -v runpodctl >/dev/null 2>&1 && [ -n "$RUNPOD_POD_ID" ]; then
    echo "stopping pod $RUNPOD_POD_ID" | tee -a "$QDIR/status.txt"; runpodctl stop pod "$RUNPOD_POD_ID"
  else
    echo "runpodctl or RUNPOD_POD_ID not available: stop the pod by hand" | tee -a "$QDIR/status.txt"
  fi
}
