#!/usr/bin/env python3
"""Patch kyutai's moshi-finetune (the checkout at ~/scratch/ece6256/moshi-finetune on ICE) for the DPO stage of
design/dialogue_test.md section 27.2, on top of the frame-weight, tag-frame and resume-weight patches (anchors on their lines).

What it adds (all off unless data.dpo is true):
  lora.init_from        a lora.safetensors to start from (the stage-1 adapter); keys must all exist in the model.
  data.dpo              rows of train_data carry "neg": [paths of rejected samples] (synth/scripts/build_dpo_pairs.py). The DPO
                        iterator draws a source by weight, walks each source in a per-epoch shuffle, and for every preferred sample
                        picks one of its rejected samples at random (seeded); both are tokenized as usual (tags applied to both) and
                        ride on Sample.neg / Batch.neg_codes with Batch.pair_keys ("<preferred>|<rejected>") and Batch.dpo_tag_frame.
  data.dpo_frames       the window: text-stream frames [tag frame, tag frame + dpo_frames) (the tag frame included).
  data.dpo_beta         beta of -log sigmoid(beta * ((lp_pos - ref_pos) - (lp_neg - ref_neg))), lp = sum over the window of the
                        log-probability of the target text token at the valid positions; two teacher-forced forwards per pair.
  data.dpo_weight, data.dpo_sft_weight    loss = sft_weight * (text + audio loss on the preferred sample, the stock weighted SFT)
                        + dpo_weight * dpo_loss. dpo_weight 0 skips the second forward (the SFT-only control on the same sampling).
  data.dpo_ref          json {pair_key: [lp_pos, lp_neg]} of the reference model. Empty with dpo_weight > 0 = the reference pass:
                        every (preferred, rejected) pair once (data.dpo_all_negs), no gradient, written to <run_dir>/dpo_ref.json,
                        then the program returns without training.
Logged each log step: dpo_loss, dpo_logp_pos, dpo_logp_neg (policy, means over the batch), dpo_margin (mean of the bracket above),
dpo_acc (share of pairs with a positive margin).

  python3 pace/patches/moshi_finetune_dpo.py ~/scratch/ece6256/moshi-finetune      # idempotent
Config (lora_dialogue.template.yaml): data.dpo, dpo_beta, dpo_frames, dpo_weight, dpo_sft_weight, dpo_ref; lora.init_from
(lora_dialogue.sbatch: DPO, DPO_BETA, DPO_FRAMES, DPO_W, SFT_W, DPO_REF, INIT_LORA).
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
    ("    resume_weight: float = 1.0\n    resume_frames: int = 6\n",
     "    resume_weight: float = 1.0\n    resume_frames: int = 6\n"
     "    # ECE 6256 DPO stage (pace/patches/moshi_finetune_dpo.py, design section 27.2): rows carry \"neg\" (rejected samples);\n"
     "    # loss = dpo_sft_weight * SFT(preferred) + dpo_weight * DPO over text frames [tag, tag + dpo_frames); dpo_ref = json of the\n"
     "    # reference log-probs (empty with dpo_weight > 0 = compute them and exit); dpo_all_negs = iterate every pair once.\n"
     "    dpo: bool = False\n    dpo_beta: float = 0.1\n    dpo_frames: int = 25\n    dpo_weight: float = 1.0\n    dpo_sft_weight: float = 1.0\n"
     "    dpo_ref: str = \"\"\n    dpo_all_negs: bool = False\n",
     "dpo_beta: float"),
])

patch(root / "finetune" / "args.py", [
    ("    ft_embed: bool = False\n\n    def __post_init__(self) -> None:\n        if self.enable:\n",
     "    ft_embed: bool = False\n    init_from: str | None = None  # ECE 6256 DPO stage: a lora.safetensors to start from\n\n"
     "    def __post_init__(self) -> None:\n        if self.enable:\n",
     "init_from: str | None"),
])

# 2. LoRA weights loaded from a checkpoint
patch(root / "finetune" / "wrapped_model.py", [
    ('            initialize_lora_parameters(model, param_dtype)\n',
     '            initialize_lora_parameters(model, param_dtype)\n'
     '            if getattr(args.lora, "init_from", None):  # ECE 6256 DPO stage: continue from a trained adapter\n'
     '                lora_sd = safetensors.torch.load_file(args.lora.init_from)\n'
     '                msd = model.state_dict()\n'
     '                missing = [k for k in lora_sd if k not in msd]\n'
     '                assert not missing, f"lora.init_from: {len(missing)} keys are not in the model, e.g. {missing[:3]}"\n'
     '                bad = [k for k, v in lora_sd.items() if tuple(v.shape) != tuple(msd[k].shape)]\n'
     '                assert not bad, f"lora.init_from: shape mismatch on {bad[:3]}"\n'
     '                model.load_state_dict({k: v.to(param_dtype) for k, v in lora_sd.items()}, strict=False)\n'
     '                n_lora = sum(1 for k in msd if "lora" in k)\n'
     '                logger.info(f"ECE 6256: LoRA weights loaded from {args.lora.init_from}: {len(lora_sd)} tensors, the model has {n_lora} LoRA tensors")\n',
     "ECE 6256 DPO stage: continue from a trained adapter"),
])

# 3. Sample / Batch fields and the tag frame
patch(root / "finetune" / "data" / "interleaver.py", [
    ("    cls: int = -1  # ECE 6256: 1 = interruption sample, 0 = side-talk, -1 = unknown\n    resume_frame: int = -1  # ECE 6256: the resume frame of the sample, -1 = none\n",
     "    cls: int = -1  # ECE 6256: 1 = interruption sample, 0 = side-talk, -1 = unknown\n    resume_frame: int = -1  # ECE 6256: the resume frame of the sample, -1 = none\n"
     "    neg: \"Sample | None\" = None  # ECE 6256 DPO: the rejected sample of this pair\n    pair_key: str = \"\"  # ECE 6256 DPO: '<preferred path>|<rejected path>'\n"
     "    dpo_tag_frame: int = -1  # ECE 6256 DPO: the tag frame (window start)\n",
     "neg: \"Sample | None\""),
    ("    cls: torch.Tensor | None = None  # ECE 6256: [B]\n    resume_frame: torch.Tensor | None = None  # ECE 6256: [B]\n",
     "    cls: torch.Tensor | None = None  # ECE 6256: [B]\n    resume_frame: torch.Tensor | None = None  # ECE 6256: [B]\n"
     "    neg_codes: torch.Tensor | None = None  # ECE 6256 DPO: [B, K, T] of the rejected samples\n    pair_keys: list | None = None  # ECE 6256 DPO\n"
     "    dpo_tag_frame: torch.Tensor | None = None  # ECE 6256 DPO: [B]\n",
     "neg_codes: torch.Tensor | None"),
    ("        cls = torch.tensor([b.cls for b in batch])\n        rfr = torch.tensor([b.resume_frame for b in batch])\n"
     "        if batch[0].condition_attributes is None:\n            return Batch(codes, frame_weights=fw, text_frame_weights=tfw, cls=cls, resume_frame=rfr)\n"
     "        return Batch(codes, [b.condition_attributes for b in batch], frame_weights=fw, text_frame_weights=tfw, cls=cls, resume_frame=rfr)\n",
     "        cls = torch.tensor([b.cls for b in batch])\n        rfr = torch.tensor([b.resume_frame for b in batch])\n"
     "        dpo = {}\n        if batch[0].neg is not None:  # ECE 6256 DPO\n"
     "            dpo = {\"neg_codes\": torch.cat([b.neg.codes for b in batch]), \"pair_keys\": [b.pair_key for b in batch],\n"
     "                   \"dpo_tag_frame\": torch.tensor([b.dpo_tag_frame for b in batch])}\n"
     "        if batch[0].condition_attributes is None:\n            return Batch(codes, frame_weights=fw, text_frame_weights=tfw, cls=cls, resume_frame=rfr, **dpo)\n"
     "        return Batch(codes, [b.condition_attributes for b in batch], frame_weights=fw, text_frame_weights=tfw, cls=cls, resume_frame=rfr, **dpo)\n",
     "ECE 6256 DPO\n            dpo = {"),
    ("            return Sample(codes, data.get(\"text_conditions\", None), frame_weights, text_frame_weights=text_fw, cls=cls, resume_frame=res_f)\n",
     "            return Sample(codes, data.get(\"text_conditions\", None), frame_weights, text_frame_weights=text_fw, cls=cls, resume_frame=res_f,\n"
     "                          dpo_tag_frame=int(tg[\"frame\"]) if tg.get(\"frame\") is not None else -1)  # ECE 6256 DPO\n",
     "dpo_tag_frame=int(tg[\"frame\"])"),
    # design section 28.2: the no-event pairs have no tag; their window start sits in "dpo" {"tag_frame"} of the json
    ("                          dpo_tag_frame=int(tg[\"frame\"]) if tg.get(\"frame\") is not None else -1)  # ECE 6256 DPO\n",
     "                          dpo_tag_frame=int(tg[\"frame\"]) if tg.get(\"frame\") is not None else int((data.get(\"dpo\") or {}).get(\"tag_frame\", -1)))  # ECE 6256 DPO (28.2: no-event pairs)\n",
     "(data.get(\"dpo\") or {}).get(\"tag_frame\""),
])

# 4. the DPO iterator
patch(root / "finetune" / "data" / "dataset.py", [
    ("    shuffle_pretrain: bool = False,\n    pairs: bool = False,\n) -> Iterator[Sample]:\n    sources, probabilities = parse_data_sources(pretrain_data=pretrain_data)\n",
     "    shuffle_pretrain: bool = False,\n    pairs: bool = False,\n    dpo: bool = False,\n    dpo_all_negs: bool = False,\n) -> Iterator[Sample]:\n"
     "    sources, probabilities = parse_data_sources(pretrain_data=pretrain_data)\n"
     "    if dpo and not is_eval:   # ECE 6256 DPO stage (design section 27.2): preferred + rejected samples\n"
     "        return get_dpo_iterator(sources, probabilities, instruct_tokenizer, rank=rank, world_size=world_size, seed=seed or 0, all_negs=dpo_all_negs)\n",
     "ECE 6256 DPO stage (design section 27.2)"),
    ("def interleave_iterators(iterators: list[Iterator], probabilities, rng):\n",
     "def get_dpo_iterator(sources, probabilities, instruct_tokenizer: InterleavedTokenizer, rank: int, world_size: int, seed: int,\n"
     "                     all_negs: bool = False) -> Iterator[Sample]:\n"
     "    \"\"\"ECE 6256 DPO (synth/scripts/build_dpo_pairs.py): every jsonl row has \"path\" (the preferred sample) and \"neg\" (paths of its\n"
     "    rejected samples). Training: a source is drawn by its weight, walked in a per-epoch shuffle, one rejected sample chosen at random\n"
     "    per visit; the preferred Sample carries the rejected one as .neg. all_negs: every (preferred, rejected) pair once, in file order\n"
     "    (the reference pass). Each file is one window, read whole and cut at duration_sec.\"\"\"\n"
     "    import random\n\n"
     "    lists = []\n"
     "    for source in sources:\n"
     "        rows = []\n"
     "        for jsonl_file in source.jsonl_files:\n"
     "            with open(jsonl_file) as f:\n"
     "                rows += [json.loads(line) for line in f if line.strip()]\n"
     "        rows = [r for r in rows if r.get(\"neg\")]\n"
     "        lists.append(rows[rank::world_size])\n"
     "    main_logger_info(f\"dpo pairs: {[len(r) for r in lists]} preferred samples per source on rank {rank}, {sum(len(x['neg']) for r in lists for x in r)} rejected\")\n"
     "    sr = instruct_tokenizer.mimi.sample_rate\n"
     "    n_max = int(instruct_tokenizer.duration_sec * sr)\n\n"
     "    def make(r, neg_path):\n"
     "        wav, _ = sphn.read(r[\"path\"], sample_rate=sr)\n"
     "        pos = instruct_tokenizer(wav[..., :n_max], 0.0, r[\"path\"])\n"
     "        wav_n, _ = sphn.read(neg_path, sample_rate=sr)\n"
     "        pos.neg = instruct_tokenizer(wav_n[..., :n_max], 0.0, neg_path)\n"
     "        pos.pair_key = r[\"path\"] + \"|\" + neg_path\n"
     "        return pos\n\n"
     "    if all_negs:\n"
     "        for rows in lists:\n"
     "            for r in rows:\n"
     "                for neg_path in r[\"neg\"]:\n"
     "                    yield make(r, neg_path)\n"
     "        return\n"
     "    rng = random.Random(seed)\n"
     "    rng_src = np.random.RandomState(seed=np.array((seed, rank)))\n"
     "    orders = [list(range(len(rows))) for rows in lists]\n"
     "    for o in orders:\n"
     "        rng.shuffle(o)\n"
     "    pos_i = [0] * len(lists)\n"
     "    epochs = [1] * len(lists)\n"
     "    while True:\n"
     "        s = int(rng_src.choice(len(lists), p=probabilities))\n"
     "        rows = lists[s]\n"
     "        if pos_i[s] >= len(rows):\n"
     "            rng.shuffle(orders[s])\n"
     "            pos_i[s] = 0\n"
     "            epochs[s] += 1\n"
     "            main_logger_info(f\"dpo source {s}: epoch {epochs[s]} on rank {rank}\")\n"
     "        r = rows[orders[s][pos_i[s]]]\n"
     "        pos_i[s] += 1\n"
     "        yield make(r, rng.choice(r[\"neg\"]))\n\n\n"
     "def interleave_iterators(iterators: list[Iterator], probabilities, rng):\n",
     "def get_dpo_iterator("),
])

patch(root / "finetune" / "data" / "data_loader.py", [
    ("    is_eval: bool,\n) -> Iterator[Batch]:\n",
     "    is_eval: bool,\n    dpo_all_negs: bool = False,  # ECE 6256 DPO: the reference pass\n) -> Iterator[Batch]:\n",
     "dpo_all_negs: bool = False,  # ECE 6256"),
    ("        pairs=getattr(args, \"pairs\", False),\n    )\n",
     "        pairs=getattr(args, \"pairs\", False),\n        dpo=getattr(args, \"dpo\", False),  # ECE 6256 DPO\n        dpo_all_negs=dpo_all_negs,\n    )\n",
     "dpo=getattr(args, \"dpo\", False)"),
])

# 5. the log-probability of the window
patch(root / "finetune" / "loss.py", [
    ("def tag_metrics(text_logits: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor, tag_ids: list):\n",
     "def dpo_logprobs(text_logits: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor, tag_frame: torch.Tensor, n_frames: int) -> torch.Tensor:\n"
     "    \"\"\"ECE 6256 DPO (design section 27.2): per sample, the sum over the text-stream frames [tag_frame, tag_frame + n_frames) of the\n"
     "    log-probability of the target token at the valid positions (text_logits [B, 1, T, V], target / target_mask [B, 1, T]). A sample\n"
     "    with tag_frame < 0 gets 0.\"\"\"\n"
     "    tgt = torch.where(target_mask, target, torch.zeros_like(target))\n"
     "    lp = torch.log_softmax(text_logits.float(), dim=-1).gather(-1, tgt[..., None]).squeeze(-1)\n"
     "    T = tgt.shape[-1]\n"
     "    ar = torch.arange(T, device=lp.device)[None, :]\n"
     "    tf = tag_frame.to(lp.device)[:, None]\n"
     "    m = (ar >= tf) & (ar < tf + int(n_frames)) & (tf >= 0)\n"
     "    m = m[:, None, :] & target_mask\n"
     "    return (lp * m.to(lp.dtype)).sum(dim=(1, 2))\n\n\n"
     "def tag_metrics(text_logits: torch.Tensor, target: torch.Tensor, target_mask: torch.Tensor, tag_ids: list):\n",
     "def dpo_logprobs("),
])

# 6. the training loop
patch(root / "train.py", [
    ("from finetune.loss import compute_loss_with_mask, window_metrics, tag_metrics\n",
     "from finetune.loss import compute_loss_with_mask, window_metrics, tag_metrics, dpo_logprobs\nimport json as _json  # ECE 6256 DPO\nimport torch.nn.functional as _F  # ECE 6256 DPO\n",
     "dpo_logprobs\nimport json as _json"),
    ("    # 11. train!\n    model.train()\n    torch.cuda.empty_cache()\n",
     "    # ECE 6256 DPO stage (pace/patches/moshi_finetune_dpo.py, design section 27.2)\n"
     "    _dpo_on = bool(getattr(args.data, \"dpo\", False))\n"
     "    _dpo_w = float(getattr(args.data, \"dpo_weight\", 1.0))\n"
     "    _sft_w = float(getattr(args.data, \"dpo_sft_weight\", 1.0))\n"
     "    _dpo_beta = float(getattr(args.data, \"dpo_beta\", 0.1))\n"
     "    _dpo_k = int(getattr(args.data, \"dpo_frames\", 25))\n"
     "    _dpo_ref = None\n"
     "    if _dpo_on and _dpo_w > 0:\n"
     "        if not args.data.dpo_ref:   # the reference pass: every pair once, no gradient, then return\n"
     "            main_logger_info(\"DPO reference pass: log-probabilities of the starting weights on every (preferred, rejected) pair\")\n"
     "            ref_loader = build_data_loader(instruct_tokenizer=interleaved_tokenizer, args=args.data, batch_size=args.batch_size, seed=args.seed,\n"
     "                                           rank=get_rank(), world_size=get_world_size(), is_eval=False, dpo_all_negs=True)\n"
     "            table = {}\n"
     "            model.eval()\n"
     "            with torch.no_grad():\n"
     "                for _b in ref_loader:\n"
     "                    _o = model(codes=_b.codes, condition_tensors=None)\n"
     "                    _lp = dpo_logprobs(_o.text_logits, _b.codes[:, : model.audio_offset], _o.text_mask, _b.dpo_tag_frame, _dpo_k)\n"
     "                    _on = model(codes=_b.neg_codes, condition_tensors=None)\n"
     "                    _ln = dpo_logprobs(_on.text_logits, _b.neg_codes[:, : model.audio_offset], _on.text_mask, _b.dpo_tag_frame, _dpo_k)\n"
     "                    for _k, _a, _c in zip(_b.pair_keys, _lp.tolist(), _ln.tolist()):\n"
     "                        table[_k] = [_a, _c]\n"
     "                    if len(table) % 200 < args.batch_size:\n"
     "                        main_logger_info(f\"DPO reference pass: {len(table)} pairs\")\n"
     "            out_p = Path(args.run_dir) / \"dpo_ref.json\"\n"
     "            if get_rank() == 0:\n"
     "                out_p.write_text(_json.dumps(table))\n"
     "                import statistics as _st\n"
     "                _m = [a - c for a, c in table.values()]\n"
     "                main_logger_info(f\"DPO reference pass done: {len(table)} pairs -> {out_p}; mean lp_pos - lp_neg {_st.mean(_m):.3f}, share positive {sum(1 for x in _m if x > 0) / len(_m):.3f}\")\n"
     "            return\n"
     "        _dpo_ref = _json.loads(Path(args.data.dpo_ref).read_text())\n"
     "        main_logger_info(f\"DPO: beta {_dpo_beta}, window {_dpo_k} frames from the tag frame, weight {_dpo_w}, SFT weight {_sft_w}; reference table {args.data.dpo_ref} ({len(_dpo_ref)} pairs)\")\n"
     "    elif _dpo_on:\n"
     "        main_logger_info(f\"DPO data without the preference term (dpo_weight 0): SFT weight {_sft_w} on the preferred samples, same sampling\")\n\n"
     "    # 11. train!\n    model.train()\n    torch.cuda.empty_cache()\n",
     "DPO reference pass"),
    ("            mb_loss = text_loss + audio_loss\n            mb_loss.backward()\n",
     "            mb_loss = text_loss + audio_loss\n"
     "            if _dpo_on:  # ECE 6256 DPO stage\n"
     "                mb_loss = _sft_w * mb_loss\n"
     "                if _dpo_w > 0 and getattr(batch, \"neg_codes\", None) is not None:\n"
     "                    lp_pos = dpo_logprobs(output.text_logits, codes[:, : model.audio_offset], output.text_mask, batch.dpo_tag_frame, _dpo_k)\n"
     "                    out_neg = model(codes=batch.neg_codes, condition_tensors=condition_tensors)\n"
     "                    lp_neg = dpo_logprobs(out_neg.text_logits, batch.neg_codes[:, : model.audio_offset], out_neg.text_mask, batch.dpo_tag_frame, _dpo_k)\n"
     "                    _ref = torch.tensor([_dpo_ref[k] for k in batch.pair_keys], device=lp_pos.device, dtype=lp_pos.dtype)\n"
     "                    margin = (lp_pos - _ref[:, 0]) - (lp_neg - _ref[:, 1])\n"
     "                    dpo_loss = -_F.logsigmoid(_dpo_beta * margin).mean()\n"
     "                    mb_loss = mb_loss + _dpo_w * dpo_loss\n"
     "                    win_metrics.update({\"dpo_loss\": dpo_loss.item(), \"dpo_logp_pos\": lp_pos.mean().item(), \"dpo_logp_neg\": lp_neg.mean().item(),\n"
     "                                        \"dpo_margin\": margin.mean().item(), \"dpo_acc\": (margin > 0).float().mean().item()})\n"
     "            mb_loss.backward()\n",
     "ECE 6256 DPO stage\n                mb_loss = _sft_w * mb_loss"),
])
# 7. per-pair weight of the preference term (design section 29.7): a jsonl row may carry "dpo_w" (default 1.0); the DPO loss of
#    the batch is mean(dpo_w_i * -logsigmoid(beta * margin_i)), so rows with dpo_w 0 go through the same sampling and SFT term and
#    contribute nothing to the preference term (dpo2n: the int / st pairs at 0, the no-answer pairs at 1). Metrics count pairs with
#    dpo_w > 0 only; a batch whose weights are all 0 skips the second forward.
patch(root / "finetune" / "data" / "interleaver.py", [
    ("    dpo_tag_frame: torch.Tensor | None = None  # ECE 6256 DPO: [B]\n",
     "    dpo_tag_frame: torch.Tensor | None = None  # ECE 6256 DPO: [B]\n    dpo_w: torch.Tensor | None = None  # ECE 6256 DPO: [B] per-pair weight of the preference term (29.7)\n",
     "dpo_w: torch.Tensor"),
    ("                   \"dpo_tag_frame\": torch.tensor([b.dpo_tag_frame for b in batch])}\n",
     "                   \"dpo_tag_frame\": torch.tensor([b.dpo_tag_frame for b in batch]),\n                   \"dpo_w\": torch.tensor([float(getattr(b, \"dpo_w\", 1.0)) for b in batch])}\n",
     "\"dpo_w\": torch.tensor"),
])
patch(root / "finetune" / "data" / "dataset.py", [
    ("        pos.pair_key = r[\"path\"] + \"|\" + neg_path\n",
     "        pos.pair_key = r[\"path\"] + \"|\" + neg_path\n        pos.dpo_w = float(r.get(\"dpo_w\", 1.0))  # ECE 6256 (29.7): per-pair weight of the preference term\n",
     "pos.dpo_w"),
    ("    main_logger_info(f\"dpo pairs: {[len(r) for r in lists]} preferred samples per source on rank {rank}, {sum(len(x['neg']) for r in lists for x in r)} rejected\")\n",
     "    main_logger_info(f\"dpo pairs: {[len(r) for r in lists]} preferred samples per source on rank {rank}, {sum(len(x['neg']) for r in lists for x in r)} rejected\")\n"
     "    main_logger_info(f\"dpo_w per source (mean weight of the preference term, rows' dpo_w, default 1): {[round(sum(float(x.get('dpo_w', 1.0)) for x in r) / max(1, len(r)), 3) for r in lists]}\")\n",
     "dpo_w per source"),
])
patch(root / "train.py", [
    ("                if _dpo_w > 0 and getattr(batch, \"neg_codes\", None) is not None:\n",
     "                if _dpo_w > 0 and getattr(batch, \"neg_codes\", None) is not None and (getattr(batch, \"dpo_w\", None) is None or float(batch.dpo_w.max()) > 0):\n",
     "dpo_w.max()"),
    ("                    dpo_loss = -_F.logsigmoid(_dpo_beta * margin).mean()\n"
     "                    mb_loss = mb_loss + _dpo_w * dpo_loss\n"
     "                    win_metrics.update({\"dpo_loss\": dpo_loss.item(), \"dpo_logp_pos\": lp_pos.mean().item(), \"dpo_logp_neg\": lp_neg.mean().item(),\n"
     "                                        \"dpo_margin\": margin.mean().item(), \"dpo_acc\": (margin > 0).float().mean().item()})\n",
     "                    _pw = batch.dpo_w.to(device=margin.device, dtype=margin.dtype) if getattr(batch, \"dpo_w\", None) is not None else torch.ones_like(margin)  # ECE 6256 (29.7)\n"
     "                    dpo_loss = (-_F.logsigmoid(_dpo_beta * margin) * _pw).mean()\n"
     "                    mb_loss = mb_loss + _dpo_w * dpo_loss\n"
     "                    _pm = _pw > 0\n"
     "                    if bool(_pm.any()):\n"
     "                        win_metrics.update({\"dpo_loss\": dpo_loss.item(), \"dpo_logp_pos\": lp_pos[_pm].mean().item(), \"dpo_logp_neg\": lp_neg[_pm].mean().item(),\n"
     "                                            \"dpo_margin\": margin[_pm].mean().item(), \"dpo_acc\": (margin[_pm] > 0).float().mean().item()})\n",
     "_pw = batch.dpo_w"),
])
# 8. pairs absent from the reference table (design 30.5): a row with dpo_w 0 may carry a placeholder rejected sample (its own path) so
#    that the paired iterator keeps it and the sampling sequence stays identical; such pairs never enter the preference term, so a
#    missing reference entry is read as [0, 0] instead of raising. Pairs with dpo_w > 0 must still be in the table (the reference pass).
patch(root / "train.py", [
    ("                    _ref = torch.tensor([_dpo_ref[k] for k in batch.pair_keys], device=lp_pos.device, dtype=lp_pos.dtype)\n",
     "                    _ref = torch.tensor([_dpo_ref.get(k, [0.0, 0.0]) for k in batch.pair_keys], device=lp_pos.device, dtype=lp_pos.dtype)  # ECE 6256 (30.5): placeholder pairs\n"
     "                    if getattr(batch, \"dpo_w\", None) is not None and any(k not in _dpo_ref and float(w) > 0 for k, w in zip(batch.pair_keys, batch.dpo_w.tolist())):\n"
     "                        raise KeyError(f\"DPO pair with dpo_w > 0 missing from the reference table: {[k for k, w in zip(batch.pair_keys, batch.dpo_w.tolist()) if k not in _dpo_ref and float(w) > 0]}\")\n",
     "_dpo_ref.get(k, [0.0, 0.0])"),
])
print("done")
