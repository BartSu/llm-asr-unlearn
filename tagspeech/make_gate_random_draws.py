#!/usr/bin/env python3
"""Pin the random forget-set draws for the TSU-ASR protocol.

Draws ``--num-draws`` distinct forget sets of ``--forget-size`` speakers from
the speakers present in a test manifest (AMI SDM test: 16 speakers, 4 protected
per draw) and writes them to ``experiments/gate_random_draws.json`` so every
later run -- gated and baseline -- scores exactly the same sets.

Usage::

    python make_gate_random_draws.py \
        --cuts data/manifests/ami-sdm_cuts_test.jsonl.gz \
        --output experiments/gate_random_draws.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuts", required=True, help="Lhotse CutSet of the test set.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-draws", type=int, default=10)
    parser.add_argument("--forget-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--enroll-bank",
        help=(
            "Restrict forget sets to speakers that have an enrollment. Retained "
            "speakers need none, so the others simply always stay in R "
            "(AliMeeting: 48 of 60 test speakers ever speak in isolation)."
        ),
    )
    args = parser.parse_args()

    from lhotse import CutSet

    speakers = sorted(
        {s.speaker for c in CutSet.from_file(args.cuts) for s in c.supervisions}
    )
    candidates = speakers
    if args.enroll_bank:
        import torch

        blob = torch.load(args.enroll_bank, map_location="cpu")
        bank = blob["bank"] if isinstance(blob, dict) and "bank" in blob else blob
        candidates = [s for s in speakers if s in bank]
        print(f"{len(candidates)}/{len(speakers)} speakers have an enrollment")
    if len(candidates) < args.forget_size:
        raise SystemExit(
            f"Only {len(candidates)} usable speakers, need at least {args.forget_size}."
        )

    rng = random.Random(args.seed)
    seen = set()
    draws = []
    # Distinct draws; with 16 choose 4 = 1820 sets, ten distinct draws are easy.
    while len(draws) < args.num_draws:
        forget = tuple(sorted(rng.sample(candidates, args.forget_size)))
        if forget in seen:
            continue
        seen.add(forget)
        draws.append(
            {
                "index": len(draws),
                "forget": list(forget),
                "retain": [s for s in speakers if s not in forget],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"seed": args.seed, "speakers": speakers, "draws": draws},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Wrote {args.num_draws} draws over {len(speakers)} speakers to {args.output}"
    )


if __name__ == "__main__":
    main()
