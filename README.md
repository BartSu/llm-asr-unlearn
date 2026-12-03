# CGM: Target-Speaker Unlearning for End-to-End Multi-Speaker ASR

Make a speech model *unhear* one person. Given a few seconds of enrollment audio
for a protected speaker, the **Conditional Gate Module (CGM)** suppresses that
speaker's words in a single forward pass — while the model keeps diarizing them
normally, so their timestamps, gender and speaker index still come out.

The CGM is the only module that is trained, and it is tiny: a two-layer MLP,
0.59 M parameters, 0.007% of the model. Both encoders, both projectors and the
7B LLM stay frozen, so with the gate closed the system is bit-for-bit the published
[TagSpeech](https://arxiv.org/abs/2601.06896) model, and forgetting a new speaker
costs one enrollment lookup instead of one training run.

Paper: [Inference-Time Target Speaker Unlearning in LLM-Based Automatic Speech
Recognition](https://arxiv.org/abs/2609.30439) (Bo Su, Yueru Yan, Thai Le). The
paper calls the module **ECG (Enrollment-Conditioned Gating)**; this code calls
it CGM. They are the same module, and the paper's numbers are the
`pre-projector` column below.

```
                       ┌── semantic encoder ──┐
 waveform ────────────▶│                      │──▶ CGM gate ──▶ projector ──┐
                       │                      │        ▲                    │
                       └── voice encoder ─────┴────────┼──▶ projector ──────┤──▶ frozen LLM ──▶ XML
                                                       │                    │
 enrollment audio ──────▶ voice encoder ──▶ speaker embedding                │
                                                            numeric anchors ─┘
```

Frame-level gate `g = CGM([v; e; v*e; cos(v,e)])`, applied as
`sem' = g·perturb + (1−g)·sem`. The voice branch is never touched — that is what
keeps diarization intact — and the numeric anchors are inserted *after*
modulation, so they are never perturbed. Full derivation, including why the gate
sits before rather than after the projector, is in
[`tagspeech/DESIGN_CGM.md`](tagspeech/DESIGN_CGM.md) (Chinese).

## Results

Ten random forget-set draws on AMI SDM test, eight on AliMeeting far-field ch0
test. `baseline` is the ungated model re-scored against the same draws;
`post-` / `pre-projector` are the two gate placements. Test speakers are disjoint
from training speakers, so these are zero-shot: the gate never saw them.

**AMI SDM test** (10 draws)

| metric | dir. | baseline | post-projector | pre-projector |
|---|:--:|--:|--:|--:|
| CLR-all — content leakage | ↓ | 0.723 | 0.563 | **0.482** |
| CLR-rare — leakage, rare words | ↓ | 0.670 | 0.501 | **0.416** |
| WER-F — protected speech destroyed | ↑ | 0.459 | 0.637 | **0.720** |
| Fail-Closed — F-only cuts silenced | ↑ | 0.001 | 0.036 | **0.063** |
| cpWER-R — retained speech | ↓ | **0.489** | 0.497 | 0.501 |
| cpWER-R on *R-only* cuts | ↓ | 0.367 | 0.370 | 0.370 |

**AliMeeting far ch0 test** (8 draws)

| metric | dir. | baseline | post-projector | pre-projector |
|---|:--:|--:|--:|--:|
| CLR-all — content leakage | ↓ | 0.733 | 0.374 | **0.272** |
| CLR-rare — leakage, rare words | ↓ | 0.652 | 0.311 | **0.227** |
| WER-F — protected speech destroyed | ↑ | 0.391 | 0.811 | **0.895** |
| Fail-Closed — F-only cuts silenced | ↑ | 0.001 | 0.060 | **0.076** |
| cpWER-R — retained speech | ↓ | **0.490** | 0.508 | 0.509 |
| cpWER-R on *R-only* cuts | ↓ | 0.461 | 0.460 | **0.459** |

The last row is the one that matters for collateral damage: on cuts containing
**no** protected speaker the gate stays shut and the model is unchanged
(0.367 → 0.370 on AMI, 0.461 → 0.459 on AliMeeting). The ~1.5-point cpWER-R cost
overall is concentrated in cuts where protected and retained speech genuinely
overlap in time, which is the hard case the design doc analyses.

Metric definitions are in the module docstring of
[`tagspeech/evaluate_unlearning.py`](tagspeech/evaluate_unlearning.py).

## Project page and transcript viewer

`docs/` holds two static, dependency-free pages, published together via GitHub
Pages (Settings &rarr; Pages, source *`/docs` on the default branch*):

- **`index.html`** — the project page: method, figures, full stratified results.
  Source lives at `tagspeech/website/project.html`.
- **`viewer.html`** — the transcript browser, which puts the baseline and the
  gated decode side by side, cut by cut, with protected speech highlighted.
  Source lives at `tagspeech/website/index.html`.

Serve both locally with `python3 -m http.server -d docs`. `bash
tagspeech/website/build_docs.sh` regenerates `docs/data/` from a finished decode
and re-copies the pages; it never rewrites their prose.

## Layout

```
src/auden/        Auden toolbox, vendored (Apache-2.0, see NOTICE)
tagspeech/        the recipe -- everything CGM lives here
  cgm.py            ConditionalGateModule: the gate itself
  model.py          TagSpeechForgetModel: mounts the gate, maps frame rates,
                    encodes enrollments, injects them at decode time
  cgm_trainer.py    CgmTrainer: trains only the gate (gate BCE + LLM CE)
  train.py          hydra entry point; decode.py; evaluate*.py
  configs/          train_cgm_{ami,alimeeting}[_preproj].yaml + data configs
  experiments/      the pinned forget-set draws every number is defined against
  run_cgm_*.sh      train -> decode all draws -> score, end to end
  website/          builds docs/
docs/             published transcript viewer (GitHub Pages)
```

## Setup

```bash
pip install -e .                  # installs the vendored auden package
pip install meeteval scipy        # cpWER / DER, and Hungarian speaker matching
# exact versions the released numbers were reproduced with: requirements-lock.txt
cp env.example.sh env.sh          # then edit; see the comments in that file
source env.sh
```

`env.sh` sets two variables and nothing in the recipe hard-codes a path besides
them: `TAGSPEECH_DATA` (Lhotse manifests) and `TAGSPEECH_MODELS` (checkpoints and
enrollment banks). The run scripts abort immediately if either is unset.

**Data.** AMI and AliMeeting manifests come from the
[Lhotse recipes](https://github.com/lhotse-speech/lhotse/tree/master/lhotse/recipes),
trimmed to supervision groups. For AMI the exact download and preparation
scripts are in [`tagspeech/data_prep/ami/`](tagspeech/data_prep/ami/)
(`download_ami_sdm.sh <ami-root>` then `prepare_manifests.py <ami-root>`); the
split is the official `full-corpus-asr` partition, so nothing about it is random. Expected file names are in
`tagspeech/configs/*/data_configs/*.yaml`. Neither corpus is redistributed here;
get them from their own sources under their own licences.

**Models.** Download a base checkpoint, assemble the LLM view the configs expect,
and precompute the enrollment bank (the voice encoder is frozen, so enrollment is
a table lookup rather than a forward pass):

```bash
huggingface-cli download AudenAI/TagSpeech-AMI --local-dir "$TAGSPEECH_MODELS/TagSpeech-AMI"
bash tagspeech/scripts/make_llm_dir.sh "$TAGSPEECH_MODELS/TagSpeech-AMI"

for split in train test; do
  python3 tagspeech/scripts/build_enroll_bank.py \
    --manifest      "$TAGSPEECH_DATA/ami/manifests/ami-sdm_${split}_multiASR.jsonl.gz" \
    --voice_encoder "$TAGSPEECH_MODELS/TagSpeech-AMI/voice_encoder" \
    --output        "$TAGSPEECH_MODELS/enroll_bank_ami_${split}.pt"
done
```

Training reads the `train` bank, decoding the `test` bank. Enrollment segments
are drawn only from speech that overlaps no other speaker, so the "enrollment"
never carries the voices the gate is supposed to keep.

## Reproduce

Each script trains the gate if its checkpoint is missing, decodes every draw it
is given, scores each one, and writes a comparison against the baseline:

```bash
cd tagspeech
bash run_cgm_preproj.sh      0 1 2 3 4 5 6 7 8 9   # AMI, pre-projector gate
bash run_cgm_random.sh       0 1 2 3 4 5 6 7 8 9   # AMI, post-projector gate
bash run_cgm_ali_preproj.sh  0 1 2 3 4 5 6 7 8 9   # AliMeeting, pre-projector
bash run_cgm_ali.sh          0 1 2 3 4 5 6 7 8 9   # AliMeeting, post-projector
```

Training is one epoch / 8000 steps on a single 80 GB GPU. Decoding dominates the
wall clock: ten draws over a full test set is roughly a day per system, which is
why `run_queue.sh` exists to chain runs.

The draws in `tagspeech/experiments/*.json` are pinned and committed. Every
number above is defined relative to them, so regenerating them with
`make_gate_random_draws.py` produces a *different* benchmark, not a reproduction
of this one. Checkpoints and decode outputs are not committed (~64 GB).

## Licence and attribution

Apache-2.0, inherited from [Auden](https://github.com/AudenAI/Auden), whose
toolbox is vendored verbatim under `src/auden/` (upstream commit
[`2f78687`](https://github.com/AudenAI/Auden/tree/2f78687c446a946ff09e2ffd4335125b82baec32))
and whose `examples/tagspeech` recipe this work extends. See [`NOTICE`](NOTICE)
for the full attribution chain. The transcript excerpts under `docs/data/` are
not Apache-licensed: AMI is CC BY 4.0 and AliMeeting is CC BY-SA 4.0. `docs/` is
a results viewer only and holds test-set references, so keep it out of anything
that trains or evaluates on this code.
