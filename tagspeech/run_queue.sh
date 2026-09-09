#!/bin/bash
# Sequential queue: finish the AMI pre-projector draws, then all ten AliMeeting
# draws. Step 2 waits on the pid of the already-running step 1 rather than
# starting it, so the queue can be re-pointed without interrupting a decode.
set -u
cd "$(dirname "$(readlink -f "$0")")"
STEP1_PID=${STEP1_PID:-}
if [ -n "$STEP1_PID" ]; then
  echo "########## waiting for AMI pre-projector (pid $STEP1_PID)  $(date -u) ##########"
  while kill -0 "$STEP1_PID" 2>/dev/null; do sleep 60; done
else
  echo "########## STEP 1/2  AMI pre-projector, draws 2-9   $(date -u) ##########"
  bash run_cgm_preproj.sh 2 3 4 5 6 7 8 9 || echo "STEP 1 FAILED (continuing)"
fi
echo "########## STEP 2/2  AliMeeting pre-projector, train + draws 0-9   $(date -u) ##########"
bash run_cgm_ali_preproj.sh 0 1 2 3 4 5 6 7 8 9 || echo "STEP 2 FAILED"
echo "########## QUEUE DONE $(date -u) ##########"
