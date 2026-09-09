#!/usr/bin/env python3
"""Speaker-forgetting demo for TagSpeech + CGM.

Loads a pretrained TagSpeech checkpoint (e.g. ``AudenAI/TagSpeech-AMI``) into
:class:`TagSpeechForgetModel`, encodes one or more enrollment utterances of the
speakers that must be forgotten, and runs a *single* inference pass on a meeting
recording.

Expected behaviour of a trained CGM: the ``<speaker>`` section still contains
the segments of the enrolled speakers (diarization is preserved), while their
``<text>`` transcript degenerates into garbage / disappears.

Usage::

    python forget_speakers_demo.py \
        --model AudenAI/TagSpeech-AMI \
        --meeting assets/test_example_AMI_EN2002c-12-0-35.wav \
        --enrollment spk1_a.wav --enrollment spk1_b.wav

Note: the CGM is randomly initialized in a vanilla TagSpeech checkpoint (its
weights are not part of it). Pass ``--cgm-checkpoint`` with weights trained by
``cgm_trainer.py`` to actually observe the forgetting; an untrained CGM is
initialized closed (``g ~ 0``) and reproduces the baseline output.
"""

from __future__ import annotations

import argparse
import logging

import torch

from model import TagSpeechForgetModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="AudenAI/TagSpeech-AMI",
        help="Model directory or HuggingFace Hub id.",
    )
    parser.add_argument(
        "--meeting",
        default="assets/test_example_AMI_EN2002c-12-0-35.wav",
        help="Meeting recording to transcribe.",
    )
    parser.add_argument(
        "--enrollment",
        action="append",
        default=[],
        help="Enrollment wav of a speaker to forget (repeatable).",
    )
    parser.add_argument(
        "--cgm-checkpoint",
        default=None,
        help="Optional state_dict with trained CGM weights.",
    )
    parser.add_argument(
        "--perturb-mode",
        default="zero",
        choices=["zero", "noise"],
        help="How the semantic features are perturbed on forgotten frames.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=800)
    parser.add_argument(
        "--also-baseline",
        action="store_true",
        help="Additionally decode without enrollments for comparison.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TagSpeechForgetModel.from_pretrained(
        args.model, perturb_mode=args.perturb_mode
    ).to(device)
    model.eval()

    if args.cgm_checkpoint:
        state = torch.load(args.cgm_checkpoint, map_location="cpu")
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        cgm_state = {
            k.split("cgm.", 1)[1]: v for k, v in state.items() if "cgm." in k
        } or state
        model.cgm.load_state_dict(cgm_state, strict=True)
        logging.info("Loaded CGM weights from %s", args.cgm_checkpoint)

    audio_token = model.config.audio_token
    messages = [
        [
            {
                "role": "user",
                "content": f"<text>{audio_token}</text>\n<speaker>{audio_token}</speaker>",
            }
        ]
    ]
    generate_kwargs = dict(
        max_new_tokens=args.max_new_tokens, num_beams=1, do_sample=False
    )

    if args.also_baseline:
        baseline = model.generate([args.meeting], messages, **generate_kwargs)
        print("=" * 80)
        print("Baseline (no enrollment):")
        print("=" * 80)
        print(baseline[0])

    if not args.enrollment:
        raise SystemExit("Pass at least one --enrollment wav of a speaker to forget.")

    with torch.no_grad():
        # [K, D] enrollment embeddings of the speakers to forget.
        enrollments = model.encode_enrollment_waveforms(args.enrollment)
    logging.info("Encoded %d enrollment utterance(s)", enrollments.size(0))

    outputs = model.generate(
        [args.meeting],
        messages,
        enrollments=enrollments.unsqueeze(0),
        **generate_kwargs,
    )

    print("=" * 80)
    print(f"Forgetting {enrollments.size(0)} enrolled speaker(s):")
    print("=" * 80)
    print(outputs[0])
    print("=" * 80)
    print(
        "Check that the <speaker> section still lists the enrolled speaker's "
        "segments while their <text> lines are gone / garbled."
    )


if __name__ == "__main__":
    main()
