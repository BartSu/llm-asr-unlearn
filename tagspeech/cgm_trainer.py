"""Trainer for the Conditional Gate Module (CGM) of ``TagSpeechForgetModel``.

Only the CGM is optimized: every other parameter (dual encoders, dual
projectors, LLM, digit embeddings) is frozen, which keeps the baseline
behaviour of TagSpeech intact and makes the run cheap.

Loss::

    L = ce_loss_weight * L_llm + gate_loss_weight * L_gate

* ``L_gate``: frame-level BCE between ``g_k [B, Tv, K]`` (CGM output, on the
  voice-encoder frame grid) and labels derived from the ``<speaker>``
  timestamps of the Lhotse supervisions. Positive slots are speakers that do
  occur in the meeting, negative slots are enrollments of speakers that do not
  occur in it (their whole gate row must stay at 0).
* ``L_llm``: the usual next-token cross entropy of the model, computed against
  the *forgotten* transcript, i.e. the reference XML with the ``<text>`` lines
  of the enrolled speakers removed while the ``<speaker>`` section is kept
  verbatim.

Enrollments come from a bank precomputed by ``scripts/build_enroll_bank.py``:
the voice encoder is frozen, so a speaker's enrollment embedding never changes
and the per-sample lookup costs nothing. The bank is built from *isolated*
speech, so an enrollment never carries the voices the gate must preserve.

Per sample the plan is:

* with probability ``forget_prob``, one to ``num_pos_enrollments`` speakers
  that *are* in the meeting become positive slots, and the LLM target drops
  their turns;
* one speaker that is *not* in the meeting is added as a negative slot whenever
  one is available, so every sample also teaches the gate to stay shut on a
  voice it must not react to.
"""

from __future__ import annotations

import logging
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from auden.trainer.ddp_trainer import BaseTrainer
from auden.utils.metric_tracker import MetricsTracker

from utils.xml_utils import construct_multi_speaker_xml

FRAME_SHIFT = 0.01  # seconds per fbank frame


def load_enroll_bank(path: str) -> Dict[str, torch.Tensor]:
    """Load a bank of enrollment embeddings, L2-normalized per embedding.

    ``build_enroll_bank.py`` stores mean-pooled voice-encoder output without
    normalization; ``TagSpeechForgetModel.encode_enrollments`` normalizes. The
    CGM must see the same geometry in training and at decode time, so the bank
    is normalized here, once.
    """
    blob = torch.load(path, map_location="cpu")
    bank = blob["bank"] if isinstance(blob, dict) and "bank" in blob else blob
    return {spk: F.normalize(emb.float(), dim=-1) for spk, emb in bank.items()}


def construct_forget_xml(cut, forget_speakers) -> str:
    """Reference XML with the transcript of ``forget_speakers`` removed.

    The ``<speaker>`` section is untouched: diarization must survive the
    forgetting, only the content of the target speakers disappears.
    """
    full = construct_multi_speaker_xml(cut)
    if not forget_speakers:
        return full

    drop_prefixes = set()
    for sup in cut.supervisions:
        if sup.speaker in forget_speakers:
            drop_prefixes.add(f"{sup.start:.2f}-{sup.start + sup.duration:.2f}>")

    kept: List[str] = []
    for line in full.split("\n"):
        if any(line.startswith(p) for p in drop_prefixes):
            continue
        kept.append(line)
    return "\n".join(kept)


class CgmTrainer(BaseTrainer):
    """Fine-tune only ``model.cgm`` of a :class:`TagSpeechForgetModel`."""

    def __init__(self, cfg, model, *args, **kwargs):
        if not hasattr(model, "cgm"):
            raise ValueError(
                "CgmTrainer expects a TagSpeechForgetModel exposing `.cgm`."
            )

        # Freeze everything but the CGM before the optimizer is built.
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.cgm.parameters():
            p.requires_grad_(True)

        super().__init__(cfg, model, *args, **kwargs)

        with open(cfg.prompt_file, "r", encoding="utf-8") as f:
            self.prompt_list = [line.strip() for line in f if line.strip()]

        cgm_cfg = cfg.trainer.get("cgm", {}) if hasattr(cfg, "trainer") else {}
        self.gate_loss_weight = float(_cfg_get(cgm_cfg, "gate_loss_weight", 1.0))
        self.ce_loss_weight = float(_cfg_get(cgm_cfg, "ce_loss_weight", 1.0))
        self.num_pos_enrollments = int(_cfg_get(cgm_cfg, "num_pos_enrollments", 2))
        self.forget_prob = float(_cfg_get(cgm_cfg, "forget_prob", 0.5))

        bank_path = _cfg_get(cgm_cfg, "enroll_bank", None)
        if not bank_path:
            raise ValueError(
                "trainer.cgm.enroll_bank is required: build one with "
                "scripts/build_enroll_bank.py."
            )
        self.enroll_bank = load_enroll_bank(bank_path)
        self.bank_speakers = sorted(self.enroll_bank)

        num_trainable = sum(p.numel() for p in self.base_model.cgm.parameters())
        logging.info(
            "[CgmTrainer] Training CGM only: %d parameters, gate_loss_weight=%.3f, "
            "forget_prob=%.2f, %d enrolled speakers from %s",
            num_trainable,
            self.gate_loss_weight,
            self.forget_prob,
            len(self.enroll_bank),
            bank_path,
        )

    # ------------------------------------------------------------------
    @property
    def base_model(self):
        """The underlying model, unwrapping DDP if needed."""
        return getattr(self.model, "module", self.model)

    def get_parameter_groups(self, model, lr):
        """Hand the optimizer the CGM and nothing else."""
        base = getattr(model, "module", model)
        return [p for p in base.cgm.parameters() if p.requires_grad]

    def _sample_embedding(self, speaker: str) -> torch.Tensor:
        """One of the speaker's enrollment embeddings, picked at random."""
        embeds = self.enroll_bank[speaker]
        return embeds[random.randrange(embeds.size(0))]

    def _build_enrollment_plan(self, cuts) -> List[List[Tuple[str, bool]]]:
        """Pick enrollment slots for each sample.

        Returns, per sample, a list of ``(speaker_id, is_positive)`` pairs.
        Positive speakers are in the meeting and must be forgotten; the negative
        speaker is not in the meeting and must leave the gate shut.
        """
        plan: List[List[Tuple[str, bool]]] = []
        for cut in cuts:
            own = {s.speaker for s in cut.supervisions}
            slots: List[Tuple[str, bool]] = []

            present = sorted(own & self.enroll_bank.keys())
            if present and random.random() < self.forget_prob:
                k = random.randint(1, min(self.num_pos_enrollments, len(present)))
                slots.extend((spk, True) for spk in random.sample(present, k))

            absent = [s for s in self.bank_speakers if s not in own]
            if absent:
                slots.append((random.choice(absent), False))
            plan.append(slots)
        return plan

    def _build_enrollments(
        self,
        plan: List[List[Tuple[str, bool]]],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[List[Optional[str]]]]:
        """Look the planned slots up in the bank -> ``[B, K, D]`` embeddings.

        Returns ``(enrollments, enrollment_mask, slot_speakers)`` where
        ``enrollment_mask`` is ``True`` on unused slots and ``slot_speakers[i][k]``
        is the speaker of a *positive* slot (``None`` for negatives / padding).
        """
        B = len(plan)
        K = max(1, max(len(slots) for slots in plan))
        enroll_dim = self.base_model.voice_encoder_dim

        enrollments = torch.zeros(B, K, enroll_dim)
        enrollment_mask = torch.ones(B, K, dtype=torch.bool)
        slot_speakers: List[List[Optional[str]]] = [[None] * K for _ in range(B)]

        for i, slots in enumerate(plan):
            for k, (speaker, is_pos) in enumerate(slots[:K]):
                enrollments[i, k] = self._sample_embedding(speaker)
                enrollment_mask[i, k] = False
                if is_pos:
                    slot_speakers[i][k] = speaker

        return enrollments.to(device), enrollment_mask.to(device), slot_speakers

    def _build_gate_labels(
        self,
        cuts,
        slot_speakers: List[List[Optional[str]]],
        voice_frame_lens: torch.Tensor,
        num_voice_frames: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Frame-level gate targets from the ``<speaker>`` timestamps.

        A frame is positive for slot ``k`` iff the speaker of that slot is
        active at that time in the meeting. Negative enrollment slots stay 0
        everywhere.
        """
        B = len(cuts)
        K = len(slot_speakers[0]) if slot_speakers else 1
        labels = torch.zeros(B, num_voice_frames, K, device=device)

        frame_duration = FRAME_SHIFT * self.base_model.voice_frame_subsampling
        for i, cut in enumerate(cuts):
            for k, speaker in enumerate(slot_speakers[i]):
                if speaker is None:
                    continue
                for sup in cut.supervisions:
                    if sup.speaker != speaker:
                        continue
                    start = int(sup.start / frame_duration)
                    end = min(
                        int((sup.start + sup.duration) / frame_duration) + 1,
                        num_voice_frames,
                    )
                    if end > start:
                        labels[i, start:end, k] = 1.0

        frame_mask = torch.arange(num_voice_frames, device=device).unsqueeze(
            0
        ) < voice_frame_lens.to(device).unsqueeze(1)
        return labels, frame_mask

    # ------------------------------------------------------------------
    def _forward_one_batch(self, batch: dict, is_training: bool, return_emb=False):
        device = self.device
        feature = batch["inputs"]
        assert feature.ndim == 3, f"Expected fbank (B, T, C), got shape {feature.shape}"
        feature = feature.to(device)

        supervisions = batch["supervisions"]
        feature_lens = supervisions["num_frames"].to(device)
        cuts = supervisions["cut"]
        batch_size = len(cuts)

        plan = self._build_enrollment_plan(cuts)
        enrollments, enrollment_mask, slot_speakers = self._build_enrollments(
            plan, device
        )

        audio_token = self.cfg.model.audio_token
        messages: List[List[Dict[str, str]]] = []
        num_protected = 0
        for i, cut in enumerate(cuts):
            forget_speakers = {s for s in slot_speakers[i] if s is not None}
            num_protected += bool(forget_speakers)
            user_content = (
                f"<text>{audio_token}</text>\n<speaker>{audio_token}</speaker>"
            )
            messages.append(
                [
                    {"role": "user", "content": user_content},
                    {
                        "role": "assistant",
                        "content": construct_forget_xml(cut, forget_speakers),
                    },
                ]
            )

        with torch.set_grad_enabled(is_training):
            max_length = getattr(self.base_model.config, "max_length", 800)
            model_outputs, acc = self.model(
                x=feature,
                x_lens=feature_lens,
                messages=messages,
                max_length=max_length,
                enrollments=enrollments,
                enrollment_mask=enrollment_mask,
            )
            ce_loss = model_outputs.loss

            g_k = self.base_model.last_gate_per_speaker
            gate_logits = self.base_model.last_gate_logits
            voice_frame_lens = self.base_model.last_voice_frame_lens
            if g_k is None or voice_frame_lens is None:
                raise RuntimeError(
                    "CGM did not run; check that enrollments reached the model."
                )

            labels, frame_mask = self._build_gate_labels(
                cuts, slot_speakers, voice_frame_lens, g_k.size(1), device
            )
            weight = (
                frame_mask.unsqueeze(-1) & (~enrollment_mask).unsqueeze(1)
            ).float()
            # BCE on the logits: plain binary_cross_entropy is unsafe under
            # autocast, and this is the better-conditioned form anyway.
            gate_loss = F.binary_cross_entropy_with_logits(
                gate_logits.float(),
                labels.float(),
                weight=weight,
                reduction="sum",
            ) / weight.sum().clamp(min=1.0)

            loss = self.ce_loss_weight * ce_loss + self.gate_loss_weight * gate_loss

        assert loss.requires_grad == is_training

        info = MetricsTracker()
        num_frames = sum(len(m[-1]["content"]) for m in messages)
        info.set_value("frames", num_frames, normalization="sum")
        info.set_value("samples", batch_size, normalization="sum")
        info.set_value("loss", loss.detach().cpu().item(), normalization="frame_avg")
        info.set_value(
            "ce_loss", ce_loss.detach().cpu().item(), normalization="frame_avg"
        )
        info.set_value(
            "gate_loss", gate_loss.detach().cpu().item(), normalization="sample_avg"
        )
        info.set_value("acc", acc, normalization="sample_avg")

        # Gate diagnostics, readable long before the loss settles: g_on is the
        # gate on frames where a protected speaker really talks, g_off is the
        # gate everywhere else (both should separate within a few hundred steps).
        with torch.no_grad():
            valid = weight.bool()  # valid frame x used enrollment slot
            on = valid & labels.bool()
            off = valid & ~labels.bool()
            g_detached = g_k.detach().float()
            if on.any():
                info.set_value(
                    "g_on",
                    g_detached[on].mean().cpu().item(),
                    normalization="sample_avg",
                )
            if off.any():
                info.set_value(
                    "g_off",
                    g_detached[off].mean().cpu().item(),
                    normalization="sample_avg",
                )
            info.set_value(
                "frac_protected", num_protected / batch_size, normalization="sample_avg"
            )

        del feature, feature_lens, messages, model_outputs
        if not is_training and torch.cuda.is_available():
            torch.cuda.empty_cache()

        return loss, info


def _cfg_get(cfg, key, default):
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        value = cfg.get(key, default)
        return default if value is None else value
    return getattr(cfg, key, default)
