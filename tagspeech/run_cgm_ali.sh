#!/bin/bash
# Randomised forget-set evaluation of the semantic-branch CGM on AliMeeting.
#
# Counterpart of run_cgm_random.sh (AMI). Decodes the AliMeeting far-field ch0
# test set once per pinned draw (15 protected of the 48 enrollable test
# speakers, i.e. 25% of the 60 test speakers -- the same protected fraction as
# the 4/16 AMI draws) with a fixed CGM checkpoint. Only the decode-time
# enrollment changes, and all test speakers are unseen in training, so every
# draw measures zero-shot forgetting.
#
#   experiments/cgm_ali/           this CGM (semantic-branch suppression)
#   experiments/cgm_ali_baseline/  the ungated decode, re-scored per draw
set -eu
cd "$(dirname "$(readlink -f "$0")")"
: "${TAGSPEECH_DATA:?set TAGSPEECH_DATA to the directory holding the lhotse manifests (see env.example.sh at the repo root)}"
: "${TAGSPEECH_MODELS:?set TAGSPEECH_MODELS to the directory holding the TagSpeech checkpoints and enrollment banks}"

CKPT=${CKPT:-experiments/train_cgm_AliMeeting/epoch-1.pt}
MANIFEST=$TAGSPEECH_DATA/alimeeting/manifests/alimeeting-ch0_test_multiASR.jsonl.gz
BANK=$TAGSPEECH_MODELS/enroll_bank_ali_test.pt
DRAWS=experiments/cgm_ali_draws.json

mkdir -p experiments/cgm_ali

N=$(python3 -c "import json;print(len(json.load(open('$DRAWS'))['draws']))")
INDICES=${*:-$(seq 0 $((N-1)))}
echo "===== draws [$INDICES] of $N, start $(date) ====="

for i in $INDICES; do
  FORGET=$(python3 -c "
import json
d = json.load(open('$DRAWS'))['draws'][$i]
print(','.join(d['forget'] if isinstance(d, dict) else d))")
  EXP="experiments/decode_Ali_cgm_r$i"

  echo "----- [draw $i/$((N-1))] $FORGET  $(date +%H:%M:%S)"

  # Decode is the only expensive step; skip it if this draw already decoded.
  F=$(ls "$EXP"/greedy_search/*.txt 2>/dev/null | head -1 || true)
  if [ -z "${F:-}" ]; then
    python3 decode.py \
      exp_dir="$EXP" \
      checkpoint.filename="$CKPT" \
      +gate.enroll_bank="$BANK" \
      +gate.forget_speakers="[$FORGET]" \
      data.test_data_config=configs/AliMeeting/data_configs/full_test_data_config.yaml \
      data.max_duration=600
    F=$(ls "$EXP"/greedy_search/*.txt 2>/dev/null | head -1)
  else
    echo "[draw $i] reusing existing decode $F"
  fi
  [ -n "$F" ] || { echo "no decode output for draw $i"; exit 1; }

  python3 evaluate_unlearning.py --xml_file "$F" --cuts "$MANIFEST" \
    --draws "$DRAWS" --draw-index "$i" --skip-missing \
    --output "experiments/cgm_ali/draw$i.json" > "experiments/cgm_ali/draw$i.txt"
  echo "[draw $i] scored -> experiments/cgm_ali/draw$i.json"
done

echo "===== draws [$INDICES] done $(date) ====="
python3 compare_gates.py \
  --system baseline=experiments/cgm_ali_baseline \
  --system semantic-cgm=experiments/cgm_ali \
  --output experiments/cgm_ali/compare.json
