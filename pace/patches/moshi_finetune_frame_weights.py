#!/usr/bin/env python3
"""Patch kyutai's moshi-finetune (the checkout at ~/scratch/ece6256/moshi-finetune on ICE) for a frame-weighted loss, the
step-2 follow-up of the dialogue test (design/dialogue_test.md section 16: the three step-2 adapters separate interruptions from
side-talk by only about +20 points, and the loss averages over every frame of the 60 s window while the decision sits in the
seconds after the event). With the patch, the frames from (event start - frame_weight_pre_s) to (max(event end, reply end) +
frame_weight_post_s) keep weight 1 and every other frame of the window gets frame_weight_outside (0 = loss only inside the
window; 1 = the unpatched behaviour). The event times come from an "event" object in the sample's <id>.json next to the
alignments ({"start", "end", "reply_start", "reply_end"} in seconds from the file's start; synth/scripts/add_event_times.py copies
them from the builder's .ref.json, build_dialogue_train.py writes them for new sets). The weights ride on Sample / Batch as
frame_weights [B, T] and multiply the mask in compute_loss_with_mask for both the text and the audio loss; the undelayed masks
are aligned with the codes' time axis, so frame t is the frame at t / 12.5 s. Every sample here is one window from 0 s (files
<= duration_sec), and start_sec is subtracted anyway.

  python3 pace/patches/moshi_finetune_frame_weights.py ~/scratch/ece6256/moshi-finetune      # idempotent
Config (lora_dialogue.template.yaml, data section): frame_weight_outside, frame_weight_pre_s, frame_weight_post_s. With
frame_weight_outside 1.0 (the default) nothing changes: no weights are built and the loss is the stock one.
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
    ('    eval_data: str = ""\n',
     '    eval_data: str = ""\n'
     '    # ECE 6256 dialogue step 2, frame-weighted loss (pace/patches/moshi_finetune_frame_weights.py): frames from (event start -\n'
     '    # frame_weight_pre_s) to (max(event end, reply end) + frame_weight_post_s) weigh 1, every other frame frame_weight_outside\n'
     '    # (1.0 = off). Event times: "event" in the sample\'s <id>.json (synth/scripts/add_event_times.py, build_dialogue_train.py).\n'
     '    frame_weight_outside: float = 1.0\n'
     '    frame_weight_pre_s: float = 1.0\n'
     '    frame_weight_post_s: float = 5.0\n',
     "frame_weight_outside: float"),
])

patch(root / "finetune" / "data" / "interleaver.py", [
    ('@dataclass\nclass Sample:\n    codes: torch.Tensor\n    condition_attributes: ConditionAttributes | None = None\n\n\n'
     '@dataclass\nclass Batch:\n    codes: torch.Tensor\n    condition_attributes: list[ConditionAttributes] | None = None\n\n'
     '    @classmethod\n    def collate(cls, batch: list[Sample]) -> "Batch":\n'
     '        codes = torch.cat([b.codes for b in batch])\n'
     '        if batch[0].condition_attributes is None:\n'
     '            return Batch(codes)\n'
     '        return Batch(codes, [b.condition_attributes for b in batch])\n',
     '@dataclass\nclass Sample:\n    codes: torch.Tensor\n    condition_attributes: ConditionAttributes | None = None\n'
     '    frame_weights: torch.Tensor | None = None  # ECE 6256: per-frame loss weights [T], InterleavedTokenizer.event_frame_weights\n\n\n'
     '@dataclass\nclass Batch:\n    codes: torch.Tensor\n    condition_attributes: list[ConditionAttributes] | None = None\n'
     '    frame_weights: torch.Tensor | None = None  # ECE 6256: [B, T]\n\n'
     '    @classmethod\n    def collate(cls, batch: list[Sample]) -> "Batch":\n'
     '        codes = torch.cat([b.codes for b in batch])\n'
     '        fw = None if batch[0].frame_weights is None else torch.stack([b.frame_weights for b in batch])\n'
     '        if batch[0].condition_attributes is None:\n'
     '            return Batch(codes, frame_weights=fw)\n'
     '        return Batch(codes, [b.condition_attributes for b in batch], frame_weights=fw)\n',
     "frame_weights: torch.Tensor | None = None  # ECE 6256: [B, T]"),
    ('        self.num_audio_frames = math.ceil(duration_sec * mimi.frame_rate)\n',
     '        self.num_audio_frames = math.ceil(duration_sec * mimi.frame_rate)\n'
     '        self.frame_weight_cfg = None  # ECE 6256: (outside, pre_s, post_s), set by train.py; None = unweighted loss\n'
     '        self._fw_logged = 0\n',
     "self.frame_weight_cfg = None"),
    ('    def __call__(self, wav: np.ndarray, start_sec: float, path: str) -> Sample:\n',
     '    def event_frame_weights(self, event, start_sec: float) -> torch.Tensor:\n'
     '        """ECE 6256 dialogue step 2 (pace/patches/moshi_finetune_frame_weights.py): per-frame loss weights of this window.\n'
     '        Frames from (event start - pre_s) to (max(event end, reply end) + post_s) weigh 1, every other frame `outside`; a\n'
     '        sample whose json has no "event", or whose event lies outside the window, weighs 1 everywhere. Times in the json are\n'
     '        seconds from the file\'s start."""\n'
     '        outside, pre_s, post_s = self.frame_weight_cfg\n'
     '        T = self.num_audio_frames\n'
     '        if not event or event.get("start") is None:\n'
     '            return torch.ones(T)\n'
     '        fps = self.mimi.frame_rate\n'
     '        start = float(event["start"])\n'
     '        end = max(float(event.get("end") or start), float(event.get("reply_end") or 0.0))\n'
     '        a = min(T, max(0, math.floor((start - pre_s - start_sec) * fps)))\n'
     '        b = min(T, max(0, math.ceil((end + post_s - start_sec) * fps)))\n'
     '        if b <= a:\n'
     '            return torch.ones(T)\n'
     '        w = torch.full((T,), float(outside))\n'
     '        w[a:b] = 1.0\n'
     '        if self._fw_logged < 3:\n'
     '            self._fw_logged += 1\n'
     '            print(f"frame weights: event {start:.2f}-{end:.2f} s -> frames [{a}, {b}) of {T} weigh 1, the rest {outside}", flush=True)\n'
     '        return w\n\n'
     '    def __call__(self, wav: np.ndarray, start_sec: float, path: str) -> Sample:\n',
     "def event_frame_weights(self, event, start_sec: float)"),
    ('            return Sample(codes, data.get("text_conditions", None))\n',
     '            frame_weights = None\n'
     '            if self.frame_weight_cfg is not None:\n'
     '                frame_weights = self.event_frame_weights(data.get("event"), start_sec)\n'
     '            return Sample(codes, data.get("text_conditions", None), frame_weights)\n',
     'self.event_frame_weights(data.get("event"), start_sec)'),
])

patch(root / "finetune" / "loss.py", [
    ('    text_padding_ids: set[int] | None = None,\n):\n'
     '    target = torch.where(target_mask, target, torch.zeros_like(target))\n\n'
     '    weights = target_mask.float()\n',
     '    text_padding_ids: set[int] | None = None,\n'
     '    frame_weights: torch.Tensor | None = None,\n):\n'
     '    target = torch.where(target_mask, target, torch.zeros_like(target))\n\n'
     '    weights = target_mask.float()\n'
     '    if frame_weights is not None:  # ECE 6256 dialogue step 2: per-frame weights [B, T] (pace/patches/moshi_finetune_frame_weights.py)\n'
     '        weights = weights * frame_weights.to(device=weights.device, dtype=weights.dtype)[:, None, :]\n',
     "frame_weights: torch.Tensor | None = None,"),
    ('    mb_loss = torch.sum(mb_loss) / torch.sum(weights)\n',
     '    mb_loss = torch.sum(mb_loss) / torch.clamp(torch.sum(weights), min=1e-6)  # ECE 6256: no 0 / 0 with zero-weighted windows\n',
     "torch.clamp(torch.sum(weights), min=1e-6)"),
])

patch(root / "train.py", [
    ('    interleaved_tokenizer = InterleavedTokenizer(\n        mimi, interleaver, duration_sec=args.duration_sec\n    )\n',
     '    interleaved_tokenizer = InterleavedTokenizer(\n        mimi, interleaver, duration_sec=args.duration_sec\n    )\n'
     '    # ECE 6256 dialogue step 2: frame-weighted loss (finetune/data/args.py; pace/patches/moshi_finetune_frame_weights.py)\n'
     '    _fw_out = float(getattr(args.data, "frame_weight_outside", 1.0))\n'
     '    if _fw_out != 1.0:\n'
     '        interleaved_tokenizer.frame_weight_cfg = (_fw_out, float(args.data.frame_weight_pre_s), float(args.data.frame_weight_post_s))\n'
     '        print(f"frame-weighted loss: frames outside the event window weigh {_fw_out}; window = [event start - "\n'
     '              f"{args.data.frame_weight_pre_s} s, max(event end, reply end) + {args.data.frame_weight_post_s} s]", flush=True)\n',
     "interleaved_tokenizer.frame_weight_cfg = ("),
    ('                    model.end_of_text_padding_id,\n                },\n            )\n',
     '                    model.end_of_text_padding_id,\n                },\n'
     '                frame_weights=getattr(batch, "frame_weights", None),\n            )\n',
     'frame_weights=getattr(batch, "frame_weights", None),\n            )\n            audio_loss'),
    ('                first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,\n            )\n',
     '                first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,\n'
     '                frame_weights=getattr(batch, "frame_weights", None),\n            )\n',
     'first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,\n                frame_weights='),
])
# Window metrics (the coordinator's request of 2026-11-19 night): mean cross-entropy and mean probability of the real token over
# the frames of weight 1, text and audio streams apart, in metrics.train.jsonl (text_loss_win, text_prob_win, audio_loss_win,
# audio_prob_win) and in the log at step 1 and the last step. Note moshi-finetune's own "prob_real_tokens" is the share of
# non-padding tokens in the batch, a data statistic, not a model probability.
patch(root / "finetune" / "loss.py", [
    ("    mb_loss = torch.sum(mb_loss) / torch.clamp(torch.sum(weights), min=1e-6)  # ECE 6256: no 0 / 0 with zero-weighted windows\n\n    return mb_loss\n",
     "    mb_loss = torch.sum(mb_loss) / torch.clamp(torch.sum(weights), min=1e-6)  # ECE 6256: no 0 / 0 with zero-weighted windows\n\n    return mb_loss\n\n\n"
     "def window_metrics(logits: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor, frame_window: torch.Tensor):\n"
     '    """ECE 6256 (pace/patches/moshi_finetune_frame_weights.py): mean cross-entropy and mean probability of the real token over\n'
     "    the valid positions whose frame lies in `frame_window` [B, T] (bool), uniform weights; (nan, nan) without such positions.\"\"\"\n"
     "    with torch.no_grad():\n"
     "        m = (target_mask & frame_window[:, None, :].to(target_mask.device)).reshape(-1)\n"
     "        if int(m.sum()) == 0:\n"
     '            return float("nan"), float("nan")\n'
     "        t = torch.where(target_mask, target, torch.zeros_like(target)).reshape(-1)[m]\n"
     "        lg = logits.reshape(-1, logits.size(-1))[m].float()\n"
     '        ce = F.cross_entropy(lg, t, reduction="none")\n'
     "        return ce.mean().item(), torch.exp(-ce).mean().item()\n",
     "def window_metrics("),
])

patch(root / "train.py", [
    ("from finetune.loss import compute_loss_with_mask\n",
     "from finetune.loss import compute_loss_with_mask, window_metrics\n",
     "compute_loss_with_mask, window_metrics"),
    ("        n_batch_tokens: int = 0\n        n_real_tokens: int = 0\n",
     "        n_batch_tokens: int = 0\n        n_real_tokens: int = 0\n        win_metrics: dict = {}  # ECE 6256: loss on the frames of weight 1\n",
     "win_metrics: dict = {}"),
    ("            mb_loss = text_loss + audio_loss\n            mb_loss.backward()\n",
     '            if getattr(batch, "frame_weights", None) is not None:  # ECE 6256: loss and real-token probability on the window frames\n'
     "                _win = batch.frame_weights.to(output.text_mask.device) >= 1.0\n"
     "                _tm = window_metrics(output.text_logits, codes[:, : model.audio_offset], output.text_mask, _win)\n"
     "                _am = window_metrics(output.logits, codes[:, model.audio_offset : model.audio_offset + model.dep_q], output.mask, _win)\n"
     '                win_metrics = {"text_loss_win": _tm[0], "text_prob_win": _tm[1], "audio_loss_win": _am[0], "audio_prob_win": _am[1]}\n'
     "            mb_loss = text_loss + audio_loss\n            mb_loss.backward()\n",
     '"text_loss_win": _tm[0]'),
    ("        # Timing\n        state.end_step(n_batch_tokens)\n",
     "        # Timing\n        state.end_step(n_batch_tokens)\n"
     "        if win_metrics and (state.step == 1 or is_last_step):  # ECE 6256: the window frames before and after the training\n"
     '            main_logger_info(f"window frames at step {state.step}: " + ", ".join(f"{k} {v:.4f}" for k, v in win_metrics.items()))\n',
     "window frames at step {state.step}"),
    ("            main_logger_info(train_log_msg(state, logs=train_logs, loss=avg_loss))\n            metrics_logger.log(train_logs, step=state.step)\n",
     "            train_logs.update(win_metrics)  # ECE 6256\n"
     "            main_logger_info(train_log_msg(state, logs=train_logs, loss=avg_loss))\n            metrics_logger.log(train_logs, step=state.step)\n",
     "train_logs.update(win_metrics)"),
])
print("done")
