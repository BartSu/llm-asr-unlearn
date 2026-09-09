#!/usr/bin/env python3
"""Precompute a bank of enrollment embeddings, one small set per speaker.

The voice encoder is frozen, so a speaker's enrollment embedding never changes
during gate training. Computing it once turns the per-sample enrollment lookup
into a table read -- no extra audio I/O, no extra fbank, no extra encoder pass
in the training loop.

We keep several embeddings per speaker (drawn from different cuts, and where
possible different meetings) so training can sample among them: that preserves
enrollment variability for later robustness ablations while staying a lookup.

Enrollment segments are chosen from speech that does *not* overlap any other
speaker, otherwise the "enrollment" would carry the very voices we want the
gate to keep.
"""

import argparse
import logging
import random
from collections import defaultdict

import torch
from lhotse import CutSet

from auden.auto.auto_model import AutoModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def overlaps_other(sup, sups) -> bool:
    a0, a1 = sup.start, sup.start + sup.duration
    for other in sups:
        if other is sup:
            continue
        if min(a1, other.start + other.duration) - max(a0, other.start) > 0.05:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--voice_encoder", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--per_speaker", type=int, default=5)
    ap.add_argument("--min_dur", type=float, default=3.0)
    ap.add_argument("--max_dur", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logging.info(f"loading voice encoder from {args.voice_encoder}")
    encoder = AutoModel.from_pretrained(args.voice_encoder).to(device).eval()

    cuts = CutSet.from_file(args.manifest)

    # candidate (cut, supervision) pairs per speaker, isolated speech only
    cands = defaultdict(list)
    for cut in cuts:
        sups = list(cut.supervisions)
        for sup in sups:
            if not (args.min_dur <= sup.duration <= args.max_dur):
                continue
            if overlaps_other(sup, sups):
                continue
            cands[sup.speaker].append((cut, sup))
    logging.info(f"{len(cands)} speakers with usable isolated segments")

    bank, meta = {}, {}
    for i, (spk, items) in enumerate(sorted(cands.items()), 1):
        # spread the picks over distinct recordings where possible
        by_rec = defaultdict(list)
        for cut, sup in items:
            by_rec[sup.recording_id].append((cut, sup))
        picks, recs = [], sorted(by_rec)
        random.shuffle(recs)
        while len(picks) < args.per_speaker and any(by_rec.values()):
            for rec in recs:
                if by_rec[rec] and len(picks) < args.per_speaker:
                    picks.append(by_rec[rec].pop(random.randrange(len(by_rec[rec]))))

        embs = []
        for cut, sup in picks:
            seg = cut.truncate(offset=sup.start, duration=sup.duration)
            audio = seg.load_audio()[0]  # (samples,) -- extract_feature wants 1-D arrays
            with torch.no_grad():
                x, x_lens = encoder.extract_feature([audio])
                out = encoder(x.to(device), x_lens.to(device))
                h, h_lens = out["encoder_out"], out["encoder_out_lens"]
                n = int(h_lens[0])
                embs.append(h[0, :n].mean(0).float().cpu())
        if embs:
            bank[spk] = torch.stack(embs)
            meta[spk] = [(c.id, round(s.start, 2), round(s.duration, 2)) for c, s in picks]
        if i % 25 == 0:
            logging.info(f"  {i}/{len(cands)} speakers")

    torch.save({"bank": bank, "meta": meta}, args.output)
    logging.info(f"saved {len(bank)} speakers -> {args.output}")

    # ---- separability check: how well do these embeddings identify a speaker?
    spks = sorted(bank)
    centroids = torch.stack([bank[s].mean(0) for s in spks])
    centroids = centroids / centroids.norm(dim=-1, keepdim=True)

    intra, inter = [], []
    for i, s in enumerate(spks):
        e = bank[s] / bank[s].norm(dim=-1, keepdim=True)
        sims = e @ e.T
        n = e.shape[0]
        if n > 1:
            intra.append(sims[~torch.eye(n, dtype=torch.bool)].mean())
        row = centroids[i] @ centroids.T
        row[i] = -1
        inter.append(row.max())
    intra = torch.stack(intra)
    inter = torch.stack(inter)

    # rank-1: does a held-out embedding match its own speaker's centroid best?
    correct = total = 0
    for i, s in enumerate(spks):
        for j in range(bank[s].shape[0]):
            q = bank[s][j]
            q = q / q.norm()
            if int((centroids @ q).argmax()) == i:
                correct += 1
            total += 1

    print(f"\nspeakers={len(spks)}  embeddings/speaker={args.per_speaker}")
    print(f"intra-speaker cosine   mean {intra.mean():.3f}   min {intra.min():.3f}")
    print(f"nearest other centroid mean {inter.mean():.3f}   max {inter.max():.3f}")
    print(f"rank-1 speaker ID on the bank itself: {100*correct/total:.1f}% ({correct}/{total})")
    print("\nA wide intra/inter gap means the gate only has to learn a threshold;")
    print("a narrow one means it must learn a discriminator, and will need more capacity.")


if __name__ == "__main__":
    main()
