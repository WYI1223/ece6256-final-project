#!/usr/bin/env python3
"""Patch kyutai's moshi-finetune (the checkout at ~/scratch/ece6256/moshi-finetune on ICE) for the decision tag of
design/dialogue_test.md section 20 (task pool B5): with data.tag_frames true, the frame named by "tag" in a sample's <id>.json
({"frame": k, "token": id}; synth/scripts/add_tag_frames.py or build_listen_targets.py writes it) takes the tag token in Moshi's
text stream, provided that frame is PAD in the stream the Interleaver built (otherwise the sample keeps no tag and is counted);
the audio codes and every other target stay as they are. The text loss can weigh the tag tokens (data.tag_weight, 1.0 = like
any word; PAD / EPAD targets already weigh text_padding_weight) and the training log gets the loss and real-token probability
on the tag frames (tag_loss, tag_prob, tag_frames per log step; printed at step 1 and the last step). A sample json with a
"window" {"start", "end"} (seconds) replaces the event-based frame-weight window by its own (section 20.2: the same window for
both classes). Applied after moshi_finetune_frame_weights.py (it anchors on that patch's lines). With tag_frames false (the
default) and no "window" fields nothing changes.

  python3 pace/patches/moshi_finetune_tag_frames.py ~/scratch/ece6256/moshi-finetune      # idempotent
Config (lora_dialogue.template.yaml, data section): tag_frames, tag_weight, tag_tokens ("<me>,<other>", for the weight and the log).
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
    ('    pairs: bool = False\n',
     '    pairs: bool = False\n'
     '    # ECE 6256 decision tag (pace/patches/moshi_finetune_tag_frames.py, design section 20): the "tag" frame of a sample\'s json\n'
     '    # takes the tag token in the text stream; tag_weight multiplies the text loss on tag tokens; tag_tokens = "<me>,<other>".\n'
     '    tag_frames: bool = False\n'
     '    tag_weight: float = 1.0\n'
     '    tag_tokens: str = ""\n',
     "tag_frames: bool"),
])

patch(root / "finetune" / "data" / "interleaver.py", [
    ('        self.frame_weight_cfg = None  # ECE 6256: (outside, pre_s, post_s), set by train.py; None = unweighted loss\n'
     '        self._fw_logged = 0\n',
     '        self.frame_weight_cfg = None  # ECE 6256: (outside, pre_s, post_s), set by train.py; None = unweighted loss\n'
     '        self._fw_logged = 0\n'
     '        self.tag_frames = False  # ECE 6256 decision tag (pace/patches/moshi_finetune_tag_frames.py), set by train.py\n'
     '        self._tag_logged = 0\n'
     '        self.tag_stats = {"applied": 0, "not_pad": 0, "out_of_range": 0, "missing": 0}\n',
     "self.tag_frames = False"),
    ('            codes = torch.cat([text_tokens, audio_tokens], dim=1)\n',
     '            if self.tag_frames:  # ECE 6256 decision tag: one PAD frame of the text stream takes the tag token\n'
     '                tg = data.get("tag")\n'
     '                if not tg:\n'
     '                    self.tag_stats["missing"] += 1\n'
     '                else:\n'
     '                    k, tid = int(tg["frame"]), int(tg["token"])\n'
     '                    if not (0 <= k < this_num_audio_frames):\n'
     '                        self.tag_stats["out_of_range"] += 1\n'
     '                    elif int(text_tokens[0, 0, k]) != self.interleaver.text_padding:\n'
     '                        self.tag_stats["not_pad"] += 1\n'
     '                        if self._tag_logged < 5:\n'
     '                            self._tag_logged += 1\n'
     '                            print(f"tag: frame {k} of {path} is not PAD ({int(text_tokens[0, 0, k])}), no tag", flush=True)\n'
     '                    else:\n'
     '                        text_tokens[0, 0, k] = tid\n'
     '                        self.tag_stats["applied"] += 1\n'
     '                        if self._tag_logged < 5:\n'
     '                            self._tag_logged += 1\n'
     '                            print(f"tag: token {tid} at frame {k} ({k / self.mimi.frame_rate:.2f} s) of {path}", flush=True)\n'
     '            codes = torch.cat([text_tokens, audio_tokens], dim=1)\n',
     "ECE 6256 decision tag: one PAD frame"),
    # design 41.2: more tags in the same sample ("tags": [{frame, token}, ...], synth/scripts/add_line_tags.py: one after every user /
    # other line); each is applied like "tag" (PAD frame only, counted otherwise); the builder has already checked PAD, so a not_pad
    # here is reported in the stats and the log
    ('                            print(f"tag: token {tid} at frame {k} ({k / self.mimi.frame_rate:.2f} s) of {path}", flush=True)\n'
     '            codes = torch.cat([text_tokens, audio_tokens], dim=1)\n',
     '                            print(f"tag: token {tid} at frame {k} ({k / self.mimi.frame_rate:.2f} s) of {path}", flush=True)\n'
     '                for tg2 in (data.get("tags") or []):  # ECE 6256 design 41.2: tags on every line\n'
     '                    k2, tid2 = int(tg2["frame"]), int(tg2["token"])\n'
     '                    if not (0 <= k2 < this_num_audio_frames):\n'
     '                        self.tag_stats["out_of_range"] += 1\n'
     '                    elif int(text_tokens[0, 0, k2]) != self.interleaver.text_padding:\n'
     '                        self.tag_stats["not_pad"] += 1\n'
     '                        print(f"tag (line): frame {k2} of {path} is not PAD ({int(text_tokens[0, 0, k2])}), no tag", flush=True)\n'
     '                    else:\n'
     '                        text_tokens[0, 0, k2] = tid2\n'
     '                        self.tag_stats["applied"] += 1\n'
     '            codes = torch.cat([text_tokens, audio_tokens], dim=1)\n',
     "ECE 6256 design 41.2: tags on every line"),
    ('    def event_frame_weights(self, event, start_sec: float) -> torch.Tensor:\n',
     '    def event_frame_weights(self, event, start_sec: float, window=None) -> torch.Tensor:\n',
     "start_sec: float, window=None"),
    ('        outside, pre_s, post_s = self.frame_weight_cfg\n'
     '        T = self.num_audio_frames\n',
     '        outside, pre_s, post_s = self.frame_weight_cfg\n'
     '        T = self.num_audio_frames\n'
     '        if window and window.get("start") is not None and window.get("end") is not None:\n'
     '            # ECE 6256 decision tag (section 20.2): the sample\'s own window [start, end] in seconds replaces the event-based one\n'
     '            fps = self.mimi.frame_rate\n'
     '            a = min(T, max(0, math.floor((float(window["start"]) - start_sec) * fps)))\n'
     '            b = min(T, max(0, math.ceil((float(window["end"]) - start_sec) * fps)))\n'
     '            if b <= a:\n'
     '                return torch.ones(T)\n'
     '            w = torch.full((T,), float(outside))\n'
     '            w[a:b] = 1.0\n'
     '            if self._fw_logged < 3:\n'
     '                self._fw_logged += 1\n'
     '                print(f"frame weights (window field): frames [{a}, {b}) of {T} weigh 1, the rest {outside}", flush=True)\n'
     '            return w\n',
     "window field"),
    ('                frame_weights = self.event_frame_weights(data.get("event"), start_sec)\n',
     '                frame_weights = self.event_frame_weights(data.get("event"), start_sec, window=data.get("window"))  # ECE 6256 section 20.2\n',
     "window=data.get"),
])

patch(root / "finetune" / "loss.py", [
    ('    frame_weights: torch.Tensor | None = None,\n):\n    target = torch.where(target_mask, target, torch.zeros_like(target))\n',
     '    frame_weights: torch.Tensor | None = None,\n'
     '    tag_ids: set[int] | None = None,  # ECE 6256 decision tag (pace/patches/moshi_finetune_tag_frames.py)\n'
     '    tag_weight: float = 1.0,\n'
     '):\n    target = torch.where(target_mask, target, torch.zeros_like(target))\n',
     "tag_ids: set[int] | None = None"),
    ('        for id in text_padding_ids:\n            weights[target == id] *= text_padding_weight\n',
     '        for id in text_padding_ids:\n            weights[target == id] *= text_padding_weight\n'
     '        if tag_ids and tag_weight != 1.0:  # ECE 6256 decision tag\n'
     '            for id in tag_ids:\n'
     '                weights[target == id] *= tag_weight\n',
     "if tag_ids and tag_weight != 1.0"),
])

patch(root / "finetune" / "loss.py", [
    ('def window_metrics(',
     'def tag_metrics(text_logits: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor, tag_ids: list):\n'
     '    """ECE 6256 decision tag (section 20): at the frames whose target is a tag token, the mean softmax probability of the correct\n'
     '    tag, of the other tag, and of the two together; (nan, nan, nan, 0) without tag frames. Sum near 1 = it knows a tag goes here;\n'
     '    P(correct) well above 0.5 on top of that = it tells the two classes apart."""\n'
     '    with torch.no_grad():\n'
     '        tg = torch.where(target_mask, target, torch.zeros_like(target))\n'
     '        m = torch.zeros_like(tg, dtype=torch.bool)\n'
     '        for t in tag_ids:\n'
     '            m |= tg == t\n'
     '        m &= target_mask\n'
     '        n = int(m.sum())\n'
     '        if n == 0 or len(tag_ids) != 2:\n'
     '            return float("nan"), float("nan"), float("nan"), 0\n'
     '        lg = text_logits.reshape(-1, text_logits.size(-1))[m.reshape(-1)].float()\n'
     '        p = torch.softmax(lg, dim=-1)\n'
     '        t = tg.reshape(-1)[m.reshape(-1)]\n'
     '        other = torch.where(t == tag_ids[0], torch.full_like(t, tag_ids[1]), torch.full_like(t, tag_ids[0]))\n'
     '        pc = p.gather(1, t[:, None]).squeeze(1)\n'
     '        po = p.gather(1, other[:, None]).squeeze(1)\n'
     '        return pc.mean().item(), po.mean().item(), (pc + po).mean().item(), n\n'
     '\n'
     '\n'
     'def window_metrics(',
     "def tag_metrics("),
])

patch(root / "train.py", [
    ('from finetune.loss import compute_loss_with_mask, window_metrics',
     'from finetune.loss import compute_loss_with_mask, window_metrics, tag_metrics',
     "window_metrics, tag_metrics"),
    ('                    win_metrics.update({"tag_loss": _tg[0], "tag_prob": _tg[1], "tag_frames": float(_tmask.sum().item())})\n',
     '                    win_metrics.update({"tag_loss": _tg[0], "tag_prob": _tg[1], "tag_frames": float(_tmask.sum().item())})\n'
     '                    _pc, _po, _ps, _ = tag_metrics(output.text_logits, codes[:, : model.audio_offset], output.text_mask, _tag_ids)\n'
     '                    win_metrics.update({"tag_p_correct": _pc, "tag_p_other": _po, "tag_p_sum": _ps})\n',
     "tag_p_correct"),
    ('              f"{args.data.frame_weight_pre_s} s, max(event end, reply end) + {args.data.frame_weight_post_s} s]", flush=True)\n',
     '              f"{args.data.frame_weight_pre_s} s, max(event end, reply end) + {args.data.frame_weight_post_s} s]", flush=True)\n'
     '    # ECE 6256 decision tag (finetune/data/args.py; pace/patches/moshi_finetune_tag_frames.py; design section 20)\n'
     '    _tag_ids = [int(t) for t in str(getattr(args.data, "tag_tokens", "")).split(",") if t.strip()]\n'
     '    _tag_on = bool(getattr(args.data, "tag_frames", False))\n'
     '    if _tag_on:\n'
     '        interleaved_tokenizer.tag_frames = True\n'
     '        print(f"decision tag: the \'tag\' frame of each sample\'s json takes the tag token; ids {_tag_ids}, "\n'
     '              f"text loss weight x{float(getattr(args.data, \'tag_weight\', 1.0))}", flush=True)\n',
     "_tag_on = bool(getattr(args.data"),
    ('                frame_weights=getattr(batch, "frame_weights", None),\n            )\n            audio_loss = compute_loss_with_mask(\n',
     '                frame_weights=getattr(batch, "frame_weights", None),\n'
     '                tag_ids=set(_tag_ids) if _tag_on else None,  # ECE 6256 decision tag\n'
     '                tag_weight=float(getattr(args.data, "tag_weight", 1.0)),\n'
     '            )\n            audio_loss = compute_loss_with_mask(\n',
     "tag_ids=set(_tag_ids) if _tag_on else None"),
    ('                win_metrics = {"text_loss_win": _tm[0], "text_prob_win": _tm[1], "audio_loss_win": _am[0], "audio_prob_win": _am[1]}\n'
     '            mb_loss = text_loss + audio_loss\n',
     '                win_metrics = {"text_loss_win": _tm[0], "text_prob_win": _tm[1], "audio_loss_win": _am[0], "audio_prob_win": _am[1]}\n'
     '            if _tag_on and _tag_ids:  # ECE 6256 decision tag: loss and real-token probability on the tag frames of this microbatch\n'
     '                _tmask = torch.zeros_like(codes[:, 0], dtype=torch.bool)\n'
     '                for _t in _tag_ids:\n'
     '                    _tmask |= codes[:, 0] == _t\n'
     '                if bool(_tmask.any()):\n'
     '                    _tg = window_metrics(output.text_logits, codes[:, : model.audio_offset], output.text_mask, _tmask)\n'
     '                    win_metrics.update({"tag_loss": _tg[0], "tag_prob": _tg[1], "tag_frames": float(_tmask.sum().item())})\n'
     '            mb_loss = text_loss + audio_loss\n',
     "ECE 6256 decision tag: loss and real-token probability"),
    ('            train_logs.update(win_metrics)  # ECE 6256\n',
     '            train_logs.update(win_metrics)  # ECE 6256\n'
     '            if _tag_on and state.step % 100 == 0:  # ECE 6256 decision tag: how many samples got their tag so far\n'
     '                main_logger_info(f"tag frames applied so far: {interleaved_tokenizer.tag_stats}")\n',
     "tag frames applied so far"),
])
