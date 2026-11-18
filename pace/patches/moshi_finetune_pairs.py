#!/usr/bin/env python3
"""Patch kyutai's moshi-finetune (the checkout at ~/scratch/ece6256/moshi-finetune on ICE) for paired batches, the "成对同批"
training of the dialogue test's step 2 (design/dialogue_test.md; task pool B7): the train jsonl rows carry "pair_id" and
"kind" (synth/scripts/build_dialogue_train.py), every pair = one side-talk sample of a script and that script's interruption
sample; pairs are shuffled per epoch and the two samples of a pair are yielded back to back, so an even batch size holds
whole pairs (batch 4 = 2 pairs). Each file is one training window (built <= duration_sec; longer files are cut at the window).

  python3 pace/patches/moshi_finetune_pairs.py ~/scratch/ece6256/moshi-finetune      # idempotent; then
  git -C ~/scratch/ece6256/moshi-finetune diff finetune/data > pace/patches/moshi_finetune_pairs.patch
Config: data.pairs: true (lora_dialogue.template.yaml). Without the flag nothing changes (the random-batch version).
"""
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
d = root / "finetune" / "data"


def patch(path: Path, pairs):
    s = path.read_text(encoding="utf-8")
    for old, new, marker in pairs:
        if marker in s:
            continue
        assert s.count(old) == 1, (path, old[:60])
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")
    print("patched", path)


patch(d / "args.py", [
    ('    train_data: str = ""\n    shuffle: bool = False\n    eval_data: str = ""\n',
     '    train_data: str = ""\n    shuffle: bool = False\n    eval_data: str = ""\n'
     '    # ECE 6256 dialogue step 2: rows of train_data carry "pair_id" / "kind"; True yields a side-talk sample and its\n'
     '    # interruption sample back to back (pairs shuffled per epoch), so an even batch holds whole pairs.\n'
     '    pairs: bool = False\n',
     "pairs: bool = False"),
])

patch(d / "data_loader.py", [
    ("        shuffle_pretrain=args.shuffle,\n    )\n",
     "        shuffle_pretrain=args.shuffle,\n        pairs=getattr(args, \"pairs\", False),\n    )\n",
     'pairs=getattr(args, "pairs", False)'),
])

patch(d / "dataset.py", [
    ("    is_eval: bool,\n    shuffle_pretrain: bool = False,\n) -> Iterator[Sample]:\n    sources, probabilities = parse_data_sources(pretrain_data=pretrain_data)\n",
     "    is_eval: bool,\n    shuffle_pretrain: bool = False,\n    pairs: bool = False,\n) -> Iterator[Sample]:\n    sources, probabilities = parse_data_sources(pretrain_data=pretrain_data)\n"
     "    if pairs and not is_eval:   # ECE 6256 dialogue step 2: paired batches, one source\n"
     "        assert len(sources) == 1, \"pairs: one train_data source\"\n"
     "        return get_pair_iterator(sources[0], instruct_tokenizer, rank=rank, world_size=world_size, seed=seed or 0)\n",
     "get_pair_iterator(sources[0]"),
    ("def interleave_iterators(iterators: list[Iterator], probabilities, rng):\n",
     '''def get_pair_iterator(
    source: DataDir | DataFile,
    instruct_tokenizer: InterleavedTokenizer,
    rank: int,
    world_size: int,
    seed: int,
) -> Iterator[Sample]:
    """ECE 6256 dialogue step 2 (synth/scripts/build_dialogue_train.py): every jsonl row has "pair_id" and "kind"; a pair is one
    side-talk sample ("kind" != "int") of a script with that script's interruption sample ("int"). Pairs are split over ranks,
    shuffled per epoch, and the two samples of a pair are yielded back to back (side-talk first), so an even batch size holds
    whole pairs. Each file is one window: it is read whole and cut at duration_sec (the builder keeps files under it)."""
    import random

    rows = []
    for jsonl_file in source.jsonl_files:
        with open(jsonl_file) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    by: dict = {}
    for r in rows:
        slot = by.setdefault(r["pair_id"], {"int": [], "st": []})
        slot["int" if r.get("kind") == "int" else "st"].append(r)
    pairs = [(st, p["int"][0]) for p in by.values() if p["int"] for st in p["st"]]
    pairs = pairs[rank::world_size]
    main_logger_info(f"pairs: {len(rows)} rows, {len(by)} pair ids, {len(pairs)} (side-talk, interruption) pairs on rank {rank}")
    rng = random.Random(seed)
    sr = instruct_tokenizer.mimi.sample_rate
    n_max = int(instruct_tokenizer.duration_sec * sr)
    epoch = 1
    while True:
        rng.shuffle(pairs)
        for st, it in pairs:
            for r in (st, it):
                wav, _ = sphn.read(r["path"], sample_rate=sr)
                yield instruct_tokenizer(wav[..., :n_max], 0.0, r["path"])
        main_logger_info(f"Rank {rank} finished pair epoch {epoch}")
        epoch += 1


def interleave_iterators(iterators: list[Iterator], probabilities, rng):
''',
     "def get_pair_iterator("),
])
print("done")
