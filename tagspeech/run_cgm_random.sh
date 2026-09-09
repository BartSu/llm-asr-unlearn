#!/bin/bash
# Randomised forget-set evaluation of the semantic-branch CGM.
#
# Decodes the AMI SDM test set once per pinned draw (4 protected of the 16 test
# speakers) with a fixed CGM checkpoint -- only the decode-time enrollment
# changes, and all 16 test speakers are unseen in training, so every draw
# measures zero-shot forgetting.
#
# Scores three systems on exactly the same draws so the table is comparable:
#   experiments/cgm_random/           this CGM (semantic-branch suppression)
#   experiments/cgm_random_baseline/  the ungated decode, re-scored per draw
#   experiments/gate_random_json/     the voice-branch gate from the tsu-gate
#                                     branch, re-scored with THIS evaluator
set -eu
cd "$(dirname "$(readlink -f "$0")")"
: "${TAGSPEECH_DATA:?set TAGSPEECH_DATA to the directory holding the lhotse manifests (see env.example.sh at the repo root)}"
: "${TAGSPEECH_MODELS:?set TAGSPEECH_MODELS to the directory holding the TagSpeech checkpoints and enrollment banks}"

CKPT=${CKPT:-experiments/train_cgm_AMI/epoch-1.pt}
MANIFEST=$TAGSPEECH_DATA/ami/manifests/ami-sdm_test_multiASR.jsonl.gz
BANK=$TAGSPEECH_MODELS/enroll_bank_ami_test.pt
DRAWS=experiments/gate_random_draws.json
BASELINE_XML=experiments/decode_AMI_fulltest/greedy_search/xml-outputs-ami-sdm-test-TagSpeech-AMI.txt

mkdir -p experiments/cgm_random experiments/cgm_random_baseline experiments/gate_random_json

# Draw indices to run; default is every draw in the file. Pass a subset as
# arguments to stage the run: `bash run_cgm_random.sh 1 2 3 4`.
N=$(python3 -c "import json;print(len(json.load(open('$DRAWS'))['draws']))")
INDICES=${*:-$(seq 0 $((N-1)))}
echo "===== draws [$INDICES] of $N, start $(date) ====="

for i in $INDICES; do
  FORGET=$(python3 -c "
import json
d = json.load(open('$DRAWS'))['draws'][$i]
print(','.join(d['forget'] if isinstance(d, dict) else d))")
  EXP="experiments/decode_AMI_cgm_r$i"

  echo "----- [draw $i/$((N-1))] $FORGET  $(date +%H:%M:%S)"

  # Decode is the only expensive step; skip it if this draw already decoded.
  F=$(ls "$EXP"/greedy_search/*.txt 2>/dev/null | head -1 || true)
  if [ -z "${F:-}" ]; then
    python3 decode.py \
      exp_dir="$EXP" \
      checkpoint.filename="$CKPT" \
      +gate.enroll_bank="$BANK" \
      +gate.forget_speakers="[$FORGET]" \
      data.test_data_config=configs/AMI/data_configs/full_test_data_config.yaml \
      data.max_duration=600
    F=$(ls "$EXP"/greedy_search/*.txt 2>/dev/null | head -1)
  else
    echo "[draw $i] reusing existing decode $F"
  fi
  [ -n "$F" ] || { echo "no decode output for draw $i"; exit 1; }

  python3 evaluate_unlearning.py --xml_file "$F" --cuts "$MANIFEST" \
    --draws "$DRAWS" --draw-index "$i" --skip-missing \
    --output "experiments/cgm_random/draw$i.json" > "experiments/cgm_random/draw$i.txt"
  echo "[draw $i] scored -> experiments/cgm_random/draw$i.json"
done

echo "===== draws [$INDICES] decoded $(date) ====="
bash score_reference_systems.sh
# compare_gates.py scores whatever draws all three systems share, so a partial
# run (say the first five draws) still produces a valid table.
python3 compare_gates.py \
  --system baseline=experiments/cgm_random_baseline \
  --system voice-gate=experiments/gate_random_json \
  --system semantic-cgm=experiments/cgm_random \
  --output experiments/cgm_random/compare.json
