#!/usr/bin/env python3
"""Patch kyutai's moshi-finetune (the checkout at ~/scratch/ece6256/moshi-finetune on ICE) for the resume-frame weight of
design/roadmap.md A (the lora_dlg_listen_tag_w1 training): on the rearranged "listen" targets (synth/scripts/build_listen_targets.py)
the first data.resume_frames frames from the resume point (the sample json's listen.resume_s: EPAD and the first word of the
response or of the continuation) get data.resume_weight in the TEXT loss only, for interruption and side-talk samples alike
(the tag frame keeps its own weight). Diagnosis behind it: the tagged adapter tags interruptions right but then often finishes
its interrupted sentence instead of answering; the mistake is the first word after the tag. The training log gets the text
loss and real-token probability on these frames, interruption samples and side-talk samples apart (resume_loss_int,
resume_prob_int, resume_loss_st, resume_prob_st, every log step; printed at step 1 and the last step). Rides on Sample /
Batch as text_frame_weights [T] / [B, T] and cls [B] (1 = interruption). Applied after moshi_finetune_frame_weights.py and
moshi_finetune_tag_frames.py (anchors on their lines). With resume_weight 1.0 (the default) nothing changes in the loss; the
metrics are still logged when the json has listen.resume_s.

  python3 pace/patches/moshi_finetune_resume_weights.py ~/scratch/ece6256/moshi-finetune      # idempotent
Config (lora_dialogue.template.yaml, data section): resume_weight, resume_frames (lora_dialogue.sbatch: RES_W, RES_K).
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()


def patch(path: Path, edits):
    s = path.read_text(encoding="utf-8")
    for old, new, marker in edits:
        if marker in s:
            continue
        assert s.count(old) == 1, (path, old[:60], s.count(old))
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")
    print("patched", path)


patch(root / "finetune" / "data" / "args.py", [
    ('    tag_tokens: str = ""\n',
     '    tag_tokens: str = ""\n'
     '    # ECE 6256 resume-frame weight (pace/patches/moshi_finetune_resume_weights.py, roadmap A): the first resume_frames frames\n'
     '    # from the sample\'s listen.resume_s weigh resume_weight in the text loss (1.0 = off); the log reads them per class anyway.\n'
     '    resume_weight: float = 1.0\n'
     '    resume_frames: int = 6\n',
     "resume_weight: float"),
])

patch(root / "finetune" / "data" / "interleaver.py", [
    ('    frame_weights: torch.Tensor | None = None  # ECE 6256: per-frame loss weights [T], InterleavedTokenizer.event_frame_weights\n',
     '    frame_weights: torch.Tensor | None = None  # ECE 6256: per-frame loss weights [T], InterleavedTokenizer.event_frame_weights\n'
     '    text_frame_weights: torch.Tensor | None = None  # ECE 6256 resume frames: text-only per-frame weights [T]\n'
     '    cls: int = -1  # ECE 6256: 1 = interruption sample, 0 = side-talk, -1 = unknown\n'
     '    resume_frame: int = -1  # ECE 6256: the resume frame of the sample, -1 = none\n',
     "text_frame_weights: torch.Tensor | None = None  # ECE 6256 resume"),
    ('    frame_weights: torch.Tensor | None = None  # ECE 6256: [B, T]\n',
     '    frame_weights: torch.Tensor | None = None  # ECE 6256: [B, T]\n'
     '    text_frame_weights: torch.Tensor | None = None  # ECE 6256 resume frames: [B, T]\n'
     '    cls: torch.Tensor | None = None  # ECE 6256: [B]\n'
     '    resume_frame: torch.Tensor | None = None  # ECE 6256: [B]\n',
     "text_frame_weights: torch.Tensor | None = None  # ECE 6256 resume frames: [B, T]"),
    ('        fw = None if batch[0].frame_weights is None else torch.stack([b.frame_weights for b in batch])\n',
     '        fw = None if batch[0].frame_weights is None else torch.stack([b.frame_weights for b in batch])\n'
     '        tfw = None if batch[0].text_frame_weights is None else torch.stack([b.text_frame_weights for b in batch])\n'
     '        cls = torch.tensor([b.cls for b in batch])\n'
     '        rfr = torch.tensor([b.resume_frame for b in batch])\n',
     "tfw = None if batch[0].text_frame_weights"),
    ('        if batch[0].condition_attributes is None:\n'
     '            return Batch(codes, frame_weights=fw)\n'
     '        return Batch(codes, [b.condition_attributes for b in batch], frame_weights=fw)\n',
     '        if batch[0].condition_attributes is None:\n'
     '            return Batch(codes, frame_weights=fw, text_frame_weights=tfw, cls=cls, resume_frame=rfr)\n'
     '        return Batch(codes, [b.condition_attributes for b in batch], frame_weights=fw, text_frame_weights=tfw, cls=cls, resume_frame=rfr)\n',
     "text_frame_weights=tfw"),
    ('        self.tag_stats = {"applied": 0, "not_pad": 0, "out_of_range": 0, "missing": 0}\n',
     '        self.tag_stats = {"applied": 0, "not_pad": 0, "out_of_range": 0, "missing": 0}\n'
     '        self.resume_cfg = None  # ECE 6256 resume frames: (weight, n_frames), set by train.py; None = no text weights\n'
     '        self._res_logged = 0\n',
     "self.resume_cfg = None"),
    ('            return Sample(codes, data.get("text_conditions", None), frame_weights)\n',
     '            # ECE 6256 resume frames (pace/patches/moshi_finetune_resume_weights.py): class, resume frame, text-only weights\n'
     '            li = data.get("listen") or {}\n'
     '            tg = data.get("tag") or {}\n'
     '            cls = 1 if tg.get("label") == "me" else (0 if tg.get("label") == "other" else -1)\n'
     '            res_f = -1\n'
     '            if li.get("resume_s") is not None:\n'
     '                res_f = int(round((float(li["resume_s"]) - start_sec) * self.mimi.frame_rate))\n'
     '                if not (0 <= res_f < self.num_audio_frames):\n'
     '                    res_f = -1\n'
     '            text_fw = None\n'
     '            if self.resume_cfg is not None and res_f >= 0:\n'
     '                w_res, k_res = self.resume_cfg\n'
     '                text_fw = torch.ones(self.num_audio_frames)\n'
     '                text_fw[res_f:min(self.num_audio_frames, res_f + int(k_res))] = float(w_res)\n'
     '                if self._res_logged < 3:\n'
     '                    self._res_logged += 1\n'
     '                    print(f"resume frames: [{res_f}, {min(self.num_audio_frames, res_f + int(k_res))}) weigh {w_res} in the text loss ({path})", flush=True)\n'
     '            return Sample(codes, data.get("text_conditions", None), frame_weights, text_frame_weights=text_fw, cls=cls, resume_frame=res_f)\n',
     "ECE 6256 resume frames (pace/patches/moshi_finetune_resume_weights.py)"),
])

patch(root / "train.py", [
    ('        print(f"decision tag: the \'tag\' frame of each sample\'s json takes the tag token; ids {_tag_ids}, "\n'
     '              f"text loss weight x{float(getattr(args.data, \'tag_weight\', 1.0))}", flush=True)\n',
     '        print(f"decision tag: the \'tag\' frame of each sample\'s json takes the tag token; ids {_tag_ids}, "\n'
     '              f"text loss weight x{float(getattr(args.data, \'tag_weight\', 1.0))}", flush=True)\n'
     '    # ECE 6256 resume-frame weight (pace/patches/moshi_finetune_resume_weights.py; roadmap A)\n'
     '    _res_w = float(getattr(args.data, "resume_weight", 1.0))\n'
     '    _res_k = int(getattr(args.data, "resume_frames", 6))\n'
     '    if _res_w != 1.0:\n'
     '        interleaved_tokenizer.resume_cfg = (_res_w, _res_k)\n'
     '        print(f"resume-frame weight: the first {_res_k} frames from each sample\'s resume point weigh x{_res_w} in the text loss", flush=True)\n',
     "_res_w = float(getattr(args.data"),
    ('                frame_weights=getattr(batch, "frame_weights", None),\n'
     '                tag_ids=set(_tag_ids) if _tag_on else None,  # ECE 6256 decision tag\n',
     '                frame_weights=_text_fw,  # ECE 6256: event-window weights times the resume-frame text weights\n'
     '                tag_ids=set(_tag_ids) if _tag_on else None,  # ECE 6256 decision tag\n',
     "frame_weights=_text_fw"),
    ('            # forward / backward\n'
     '            output = model(codes=codes, condition_tensors=condition_tensors)\n',
     '            # forward / backward\n'
     '            output = model(codes=codes, condition_tensors=condition_tensors)\n'
     '            _text_fw = getattr(batch, "frame_weights", None)  # ECE 6256 resume frames: text-only weights on top of the window\n'
     '            _tfw = getattr(batch, "text_frame_weights", None)\n'
     '            if _tfw is not None:\n'
     '                _text_fw = _tfw if _text_fw is None else _text_fw * _tfw\n',
     "_text_fw = getattr(batch"),
    ('            mb_loss = text_loss + audio_loss\n',
     '            _rf = getattr(batch, "resume_frame", None)  # ECE 6256 resume frames: text loss / probability on the first _res_k frames, per class\n'
     '            if _rf is not None and bool((_rf >= 0).any()):\n'
     '                _T = codes.shape[-1]\n'
     '                _ar = torch.arange(_T, device=codes.device)[None, :]\n'
     '                _rf_d = _rf.to(codes.device)[:, None]\n'
     '                _rmask = (_ar >= _rf_d) & (_ar < _rf_d + _res_k) & (_rf_d >= 0)\n'
     '                _cls = getattr(batch, "cls").to(codes.device)\n'
     '                for _c, _name in ((1, "int"), (0, "st")):\n'
     '                    _m = _rmask & (_cls == _c)[:, None]\n'
     '                    if bool(_m.any()):\n'
     '                        _rm = window_metrics(output.text_logits, codes[:, : model.audio_offset], output.text_mask, _m)\n'
     '                        win_metrics.update({f"resume_loss_{_name}": _rm[0], f"resume_prob_{_name}": _rm[1]})\n'
     '            mb_loss = text_loss + audio_loss\n',
     "resume_loss_"),
])
