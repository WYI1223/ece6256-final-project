#!/usr/bin/env python3
"""Advantage-weighted likelihood on the model's own rollouts (design/dialogue_test.md sections 30.3 / 30.5, the policy-gradient
branch), applied on top of pace/patches/moshi_finetune_dpo.py (run that first). Idempotent: every edit carries a marker.

A sample whose json has "pg" (pace/scripts/rollout_pg_samples.py) is one rollout: its wav holds the scripted prefix and the rollout's
own audio, and "pg" holds the text tokens the model sampled for the content frames [cut, cut + n), the group-normalised advantage,
the reward, and (when the sampler stored them) the sampling policy's log-probability of each sampled text token (temperature 1).
  data path   the text stream the Interleaver rebuilds from the word alignments is overwritten on [cut, cut + n) with the sampled
              tokens (so the loss sees exactly the sampled sequence); the sample's frame weights are 0, so it contributes nothing to
              the stock (SFT) loss; pg_adv / pg_cut / pg_len / pg_ref_logp ride on the Sample and the Batch
  loss        pg_weight * [ -sum_b adv_b * sum_t lp_text(b, t) / n_tok  +  pg_audio_weight * (the same over the dep_q audio codebooks) ]
              over the frames [cut, cut + min(n, pg_frames)) of the rollout samples of the micro-batch, plus
              pg_kl_beta * mean_t ( exp(ref - lp) - (ref - lp) - 1 )   (the k3 estimator of KL(pi || pi_ref) on the text tokens whose
              reference log-prob is known); samples of other sources in the same batch go through the stock loss as usual = the SFT anchor.
              No clipping (design 30.3: the sampler's temperature / top-k make the ratio ill-defined).
  metrics     pg_text_lp, pg_audio_lp, pg_kl, pg_adv_abs, pg_tokens (per micro-batch with rollout samples)
Config (lora_dialogue.template.yaml): data.pg, pg_weight, pg_audio_weight, pg_kl_beta, pg_frames (lora_dialogue.sbatch: PG, PG_W, PG_AUDIO_W,
PG_KL, PG_FRAMES).
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()


def patch(path: Path, edits):
    s = path.read_text(encoding="utf-8")
    for old, new, marker in edits:
        if marker in s:
            continue
        assert s.count(old) == 1, (path, old[:70], s.count(old))
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")
    print("patched", path)


# 1. config keys
patch(root / "finetune" / "data" / "args.py", [
    ("    dpo: bool = False\n",
     "    # ECE 6256 policy gradient (pace/patches/moshi_finetune_pg.py, design 30.3 / 30.5): samples whose json has \"pg\" are the model's\n"
     "    # own rollouts; loss += pg_weight * advantage-weighted negative log-likelihood of the sampled text (and, times pg_audio_weight,\n"
     "    # audio) tokens on [cut, cut + pg_frames) + pg_kl_beta * k3-KL to the sampling policy's stored text log-probs.\n"
     "    pg: bool = False\n    pg_weight: float = 1.0\n    pg_audio_weight: float = 1.0\n    pg_kl_beta: float = 0.0\n    pg_frames: int = 25\n"
     "    dpo: bool = False\n",
     "pg_kl_beta: float"),
])

# 2. Sample / Batch fields
patch(root / "finetune" / "data" / "interleaver.py", [
    ("    dpo_tag_frame: int = -1  # ECE 6256 DPO: the tag frame (window start)\n",
     "    dpo_tag_frame: int = -1  # ECE 6256 DPO: the tag frame (window start)\n"
     "    pg_adv: float = 0.0  # ECE 6256 PG: group-normalised advantage of a rollout sample (0 = not a rollout sample)\n"
     "    pg_cut: int = -1  # ECE 6256 PG: first sampled frame\n"
     "    pg_len: int = 0  # ECE 6256 PG: sampled frames\n"
     "    pg_ref_logp: torch.Tensor | None = None  # ECE 6256 PG: [T] reference log-prob of the sampled text token (nan where unknown)\n",
     "pg_adv: float"),
    ("    dpo_w: torch.Tensor | None = None  # ECE 6256 DPO: [B] per-pair weight of the preference term (29.7)\n",
     "    dpo_w: torch.Tensor | None = None  # ECE 6256 DPO: [B] per-pair weight of the preference term (29.7)\n"
     "    pg_adv: torch.Tensor | None = None  # ECE 6256 PG: [B]\n    pg_cut: torch.Tensor | None = None  # ECE 6256 PG: [B]\n"
     "    pg_len: torch.Tensor | None = None  # ECE 6256 PG: [B]\n    pg_ref_logp: torch.Tensor | None = None  # ECE 6256 PG: [B, T]\n",
     "pg_adv: torch.Tensor"),
    ("        dpo = {}\n        if batch[0].neg is not None:  # ECE 6256 DPO\n",
     "        dpo = {}\n"
     "        if any(getattr(b, \"pg_adv\", 0.0) != 0.0 or getattr(b, \"pg_cut\", -1) >= 0 for b in batch):  # ECE 6256 PG\n"
     "            T = codes.shape[-1]\n"
     "            dpo.update({\"pg_adv\": torch.tensor([float(getattr(b, \"pg_adv\", 0.0)) for b in batch]),\n"
     "                        \"pg_cut\": torch.tensor([int(getattr(b, \"pg_cut\", -1)) for b in batch]),\n"
     "                        \"pg_len\": torch.tensor([int(getattr(b, \"pg_len\", 0)) for b in batch]),\n"
     "                        \"pg_ref_logp\": torch.stack([b.pg_ref_logp if getattr(b, \"pg_ref_logp\", None) is not None else torch.full((T,), float(\"nan\")) for b in batch])})\n"
     "        if batch[0].neg is not None:  # ECE 6256 DPO\n",
     "\"pg_adv\": torch.tensor"),
    # the data path: sampled tokens into the text stream, zero frame weights, the PG fields
    ("            return Sample(codes, data.get(\"text_conditions\", None), frame_weights, text_frame_weights=text_fw, cls=cls, resume_frame=res_f,\n",
     "            pg = data.get(\"pg\")  # ECE 6256 PG (pace/patches/moshi_finetune_pg.py): a rollout sample\n"
     "            pg_adv, pg_cut, pg_len, pg_ref = 0.0, -1, 0, None\n"
     "            if pg:\n"
     "                c0 = int(pg[\"cut_frame\"]) - int(round(start_sec * self.mimi.frame_rate))\n"
     "                toks = [int(t) for t in pg[\"text_tokens\"]]\n"
     "                n = max(0, min(len(toks), self.num_audio_frames - c0))\n"
     "                if 0 <= c0 < self.num_audio_frames and n > 0:\n"
     "                    codes[0, 0, c0:c0 + n] = torch.tensor(toks[:n], dtype=codes.dtype)\n"
     "                    pg_adv, pg_cut, pg_len = float(pg.get(\"advantage\", 0.0)), c0, n\n"
     "                    pg_ref = torch.full((self.num_audio_frames,), float(\"nan\"))\n"
     "                    rl = pg.get(\"ref_logp\")\n"
     "                    if rl:\n"
     "                        pg_ref[c0:c0 + n] = torch.tensor([float(v) for v in rl[:n]], dtype=torch.float32)\n"
     "                frame_weights = torch.zeros(self.num_audio_frames)  # no stock (SFT) loss on a rollout sample\n"
     "                text_fw = None\n"
     "                if self._pg_logged < 3:\n"
     "                    self._pg_logged += 1\n"
     "                    print(f\"pg: {n} sampled text frames from {c0} written into the stream of {path}, advantage {pg_adv:+.3f}\", flush=True)\n"
     "            return Sample(codes, data.get(\"text_conditions\", None), frame_weights, text_frame_weights=text_fw, cls=cls, resume_frame=res_f,\n"
     "                          pg_adv=pg_adv, pg_cut=pg_cut, pg_len=pg_len, pg_ref_logp=pg_ref,\n",
     "pg_adv=pg_adv, pg_cut=pg_cut"),
    ("        self._res_logged = 0\n", "        self._res_logged = 0\n        self._pg_logged = 0  # ECE 6256 PG\n", "_pg_logged = 0"),
])

# 3. the loss
patch(root / "train.py", [
    ("    # ECE 6256 DPO stage (pace/patches/moshi_finetune_dpo.py, design section 27.2)\n",
     "    # ECE 6256 PG (pace/patches/moshi_finetune_pg.py, design 30.3 / 30.5)\n"
     "    _pg_on = bool(getattr(args.data, \"pg\", False))\n"
     "    _pg_w = float(getattr(args.data, \"pg_weight\", 1.0))\n"
     "    _pg_aw = float(getattr(args.data, \"pg_audio_weight\", 1.0))\n"
     "    _pg_kl = float(getattr(args.data, \"pg_kl_beta\", 0.0))\n"
     "    _pg_k = int(getattr(args.data, \"pg_frames\", 25))\n"
     "    if _pg_on:\n"
     "        main_logger_info(f\"PG: advantage-weighted likelihood on rollout samples, weight {_pg_w}, audio weight {_pg_aw}, KL beta {_pg_kl}, window {_pg_k} frames; other sources = the SFT anchor\")\n"
     "    # ECE 6256 DPO stage (pace/patches/moshi_finetune_dpo.py, design section 27.2)\n",
     "_pg_on = bool"),
    ("            mb_loss = text_loss + audio_loss\n            if _dpo_on:  # ECE 6256 DPO stage\n",
     "            mb_loss = text_loss + audio_loss\n"
     "            if _pg_on and getattr(batch, \"pg_adv\", None) is not None and bool((batch.pg_adv != 0).any()):  # ECE 6256 PG\n"
     "                _adv = batch.pg_adv.to(codes.device)\n"
     "                _T = codes.shape[-1]\n"
     "                _ar = torch.arange(_T, device=codes.device)[None, :]\n"
     "                _c0 = batch.pg_cut.to(codes.device)[:, None]\n"
     "                _n = torch.minimum(batch.pg_len.to(codes.device), torch.full_like(batch.pg_len.to(codes.device), _pg_k))[:, None]\n"
     "                _pm = (_ar >= _c0) & (_ar < _c0 + _n) & (_c0 >= 0) & (_adv != 0)[:, None]          # [B, T]\n"
     "                _tt = codes[:, : model.audio_offset]\n"
     "                _tmask_pg = _pm[:, None, :] & output.text_mask\n"
     "                _lpt = torch.log_softmax(output.text_logits.float(), dim=-1).gather(-1, torch.where(output.text_mask, _tt, torch.zeros_like(_tt))[..., None]).squeeze(-1)\n"
     "                _lpt = torch.where(_tmask_pg, _lpt, torch.zeros_like(_lpt))  # masked positions can be nan (-inf logits); nan * 0 is nan\n"
     "                _ntok = torch.clamp(_tmask_pg.sum(), min=1).to(_lpt.dtype)\n"
     "                _pg_text = -(_adv[:, None, None] * _lpt * _tmask_pg.to(_lpt.dtype)).sum() / _ntok\n"
     "                _at = codes[:, model.audio_offset : model.audio_offset + model.dep_q]\n"
     "                _amask_pg = _pm[:, None, :] & output.mask\n"
     "                _lpa = torch.log_softmax(output.logits.float(), dim=-1).gather(-1, torch.where(output.mask, _at, torch.zeros_like(_at))[..., None]).squeeze(-1)\n"
     "                _lpa = torch.where(_amask_pg, _lpa, torch.zeros_like(_lpa))\n"
     "                _natok = torch.clamp(_amask_pg.sum(), min=1).to(_lpa.dtype)\n"
     "                _pg_audio = -(_adv[:, None, None] * _lpa * _amask_pg.to(_lpa.dtype)).sum() / _natok\n"
     "                _pg_loss = _pg_w * (_pg_text + _pg_aw * _pg_audio)\n"
     "                _kl = torch.zeros((), device=codes.device)\n"
     "                if _pg_kl > 0 and getattr(batch, \"pg_ref_logp\", None) is not None:\n"
     "                    _ref = batch.pg_ref_logp.to(codes.device)\n"
     "                    _km = _pm & ~torch.isnan(_ref)\n"
     "                    if bool(_km.any()):\n"
     "                        _r = (_ref - _lpt[:, 0]).masked_fill(~_km, 0.0)\n"
     "                        _k3 = (torch.exp(_r) - _r - 1.0) * _km.to(_r.dtype)\n"
     "                        _kl = _k3.sum() / _km.sum().to(_r.dtype)\n"
     "                        _pg_loss = _pg_loss + _pg_kl * _kl\n"
     "                mb_loss = mb_loss + _pg_loss\n"
     "                win_metrics.update({\"pg_loss\": _pg_loss.item(), \"pg_text_lp\": ((_lpt * _tmask_pg).sum() / _ntok).item(), \"pg_audio_lp\": ((_lpa * _amask_pg).sum() / _natok).item(),\n"
     "                                    \"pg_kl\": _kl.item(), \"pg_adv_abs\": _adv.abs().mean().item(), \"pg_tokens\": float(_tmask_pg.sum().item()), \"pg_samples\": float((_adv != 0).sum().item())})\n"
     "            if _dpo_on:  # ECE 6256 DPO stage\n",
     "ECE 6256 PG\n                _adv = batch.pg_adv"),
])
# 4. fix-up for installs patched before the nan guard (the smoke 7293003 lost its loss to nan * 0 on masked audio positions)
patch(root / "train.py", [
    ("                _ntok = torch.clamp(_tmask_pg.sum(), min=1).to(_lpt.dtype)\n",
     "                _lpt = torch.where(_tmask_pg, _lpt, torch.zeros_like(_lpt))  # masked positions can be nan (-inf logits); nan * 0 is nan\n"
     "                _ntok = torch.clamp(_tmask_pg.sum(), min=1).to(_lpt.dtype)\n",
     "torch.where(_tmask_pg, _lpt"),
    ("                _natok = torch.clamp(_amask_pg.sum(), min=1).to(_lpa.dtype)\n",
     "                _lpa = torch.where(_amask_pg, _lpa, torch.zeros_like(_lpa))\n"
     "                _natok = torch.clamp(_amask_pg.sum(), min=1).to(_lpa.dtype)\n",
     "torch.where(_amask_pg, _lpa"),
])
print("done")
