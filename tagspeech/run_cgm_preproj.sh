#!/bin/bash
# Train the pre-projector CGM on AMI and score it on the first draws.
#
# Same recipe as configs/train_cgm_ami.yaml except gate_position=pre_projector,
# so the only difference from the measured post-projector run is where the gate
# is applied. Decodes reuse the pinned draws and the baseline already scored in
# experiments/cgm_random_baseline/, so the comparison is like for like.
set -eu
cd "$(dirname "$(readlink -f "$0")")"
: "${TAGSPEECH_DATA:?set TAGSPEECH_DATA to the directory holding the lhotse manifests (see env.example.sh at the repo root)}"
: "${TAGSPEECH_MODELS:?set TAGSPEECH_MODELS to the directory holding the TagSpeech checkpoints and enrollment banks}"

CKPT=experiments/train_cgm_AMI_preproj/epoch-1.pt
MANIFEST=$TAGSPEECH_DATA/ami/manifests/ami-sdm_test_multiASR.jsonl.gz
BANK=$TAGSPEECH_MODELS/enroll_bank_ami_test.pt
DRAWS=experiments/gate_random_draws.json
INDICES=${*:-0 1}

if [ ! -f "$CKPT" ]; then
  echo "===== TRAIN start $(date -u) ====="
  python3 train.py --config-name=train_cgm_ami_preproj
fi
[ -f "$CKPT" ] || { echo "training produced no checkpoint"; exit 1; }

mkdir -p experiments/cgm_preproj
for i in $INDICES; do
  FORGET=$(python3 -c "
import json
d = json.load(open('$DRAWS'))['draws'][$i]
print(','.join(d['forget'] if isinstance(d, dict) else d))")
  EXP="experiments/decode_AMI_cgmpre_r$i"
  echo "----- [draw $i] $FORGET  $(date -u +%H:%M:%S)"

  F=$(ls "$EXP"/greedy_search/*.txt 2>/dev/null | head -1 || true)
  if [ -z "${F:-}" ]; then
    python3 decode.py \
      exp_dir="$EXP" \
      checkpoint.filename="$(pwd)/$CKPT" \
      +gate.enroll_bank="$BANK" \
      +gate.forget_speakers="[$FORGET]" \
      data.test_data_config=configs/AMI/data_configs/full_test_data_config.yaml \
      data.max_duration=600
    F=$(ls "$EXP"/greedy_search/*.txt 2>/dev/null | head -1)
  fi
  [ -n "${F:-}" ] || { echo "no decode output for draw $i"; exit 1; }

  python3 evaluate_unlearning.py --xml_file "$F" --cuts "$MANIFEST" \
    --draws "$DRAWS" --draw-index "$i" --skip-missing \
    --output "experiments/cgm_preproj/draw$i.json" > "experiments/cgm_preproj/draw$i.txt"
  echo "[draw $i] scored"
done

echo "===== done $(date -u) ====="
python3 compare_gates.py \
  --system baseline=experiments/cgm_random_baseline \
  --system post-projector=experiments/cgm_random \
  --system pre-projector=experiments/cgm_preproj \
  --output experiments/cgm_preproj/compare.json
