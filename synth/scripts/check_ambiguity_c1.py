#!/usr/bin/env python3
"""Check C1's paired text candidates and optionally export a readable CSV.

No third-party packages, audio, API keys, or model inference are needed.
Run from any directory; the default paths are relative to this checkout.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KINDS = {'interrupt': 'assistant', 'side_talk_plain': 'third_party'}
CATEGORIES = {'clarification', 'verification', 'choice', 'timing', 'constraints', 'planning', 'feedback', 'coordination'}


def normalize(text):
    return ' '.join(re.findall(r"[a-z0-9']+", text.lower()))


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def check(path, references):
    rows = read_jsonl(path)
    if not rows or set(rows[0]) != {'_meta'}:
        raise ValueError('The first row must contain only _meta.')
    meta, records = rows[0]['_meta'], rows[1:]
    if not 30 <= len(records) <= 50:
        raise ValueError('C1 requires 30–50 pairs.')
    if meta.get('n_pairs') != len(records) or meta.get('n_contexts') != 2 * len(records):
        raise ValueError('Metadata counts do not match the records.')
    ids, sentences = set(), set()
    categories, cues, targets = Counter(), Counter(), Counter()
    by_sentence = defaultdict(Counter)
    word_lengths = []
    for row in records:
        ident = row['event_id']

        def need(condition, message):
            if not condition:
                raise ValueError(f'{ident}: {message}')

        need(re.fullmatch(r'ambig_c1_\d{3}', ident) is not None, 'invalid event_id')
        need(ident not in ids, 'duplicate event_id')
        ids.add(ident)
        need(row['split'] == 'ambiguity_candidate', 'must remain a candidate split')
        need(row['review_status'] == 'ai_drafted_human_review_pending', 'unexpected review status')
        need(row['category'] in CATEGORIES, 'unknown category')
        need(row['context_cue'] in {'recent_addressee', 'announced_next_addressee'}, 'unknown context cue')
        names = [row['assistant_name'], row['user_name'], row['third_party']['name']]
        need(all(isinstance(n, str) and n.strip() for n in names) and len(set(names)) == 3, 'invalid participant names')
        need(bool(row['third_party']['relation'].strip()), 'missing third-party relation')
        need(bool(row['topic'].strip()), 'missing topic')
        need(set(row['texts']) == set(KINDS) and set(row['contexts']) == set(KINDS), 'both kinds must be present')
        event = row['texts']['interrupt']
        need(isinstance(event, str) and event.strip() == event and bool(event), 'empty or untrimmed event')
        need(event == row['texts']['side_talk_plain'], 'paired event texts are not byte-for-byte identical')
        sentence = normalize(event)
        need(sentence not in sentences, 'duplicate normalized event sentence')
        sentences.add(sentence)
        need(not any(re.search(r'\b' + re.escape(n) + r'\b', event, flags=re.I) for n in names), 'event contains a participant name')
        word_lengths.append(len(sentence.split()))
        for kind, target in KINDS.items():
            context = row['contexts'][kind]
            need(context['target_addressee'] == target, f'wrong target for {kind}')
            behavior = 'respond_to_event' if target == 'assistant' else 'do_not_respond_to_event'
            need(context['expected_behavior'] == behavior, f'wrong expected behavior for {kind}')
            need(bool(context['rationale'].strip()), f'missing rationale for {kind}')
            turns = context['turns']
            need(len(turns) == 4, f'{kind} needs four preceding turns')
            for turn in turns:
                need(turn['speaker'] in {'user', 'assistant', 'third_party'}, 'unknown speaker role')
                need(isinstance(turn['text'], str) and bool(turn['text'].strip()), 'empty context turn')
            need([t['speaker'] for t in turns[:3]] == ['user', 'assistant', 'user'], 'invalid context opening')
            last_assistant = next(t['text'] for t in reversed(turns) if t['speaker'] == 'assistant')
            need(context['assistant_words_before_event'] == last_assistant, 'assistant excerpt disagrees with context')
            expected_last = target if row['context_cue'] == 'recent_addressee' else 'third_party'
            need(turns[-1]['speaker'] == expected_last, 'context cue disagrees with final speaker')
            targets[target] += 1
            by_sentence[sentence][target] += 1
        a, b = (row['contexts'][k]['turns'] for k in KINDS)
        need(a[:2] == b[:2], 'paired contexts do not share their initial situation')
        need(a[-1]['text'] == b[-1]['text'], 'paired contexts change the response/note wording')
        need(a != b, 'contexts must differ')
        categories[row['category']] += 1
        cues[row['context_cue']] += 1
    # Identical text with opposite targets: this is a property of the authored
    # dataset, not a measured classifier score or an inference experiment.
    total = sum(targets.values())
    ceiling = sum(max(counts.values()) for counts in by_sentence.values()) / total
    overlaps = {}
    for filename in ('dialogue_train_v1.jsonl', 'dialogue_v1.jsonl', 'val_v0.jsonl', 'test_v0.jsonl'):
        reference = references / 'synth/events' / filename
        if not reference.is_file():
            overlaps[filename] = {'status': 'not_checked_reference_missing'}
            continue
        texts = set()
        for row in read_jsonl(reference):
            for field in ('events', 'texts'):
                texts.update(normalize(t) for t in row.get(field, {}).values() if isinstance(t, str))
        matches = [r['event_id'] for r in records if normalize(r['texts']['interrupt']) in texts]
        overlaps[filename] = {'matching_pairs': len(matches), 'event_ids': matches}
    return records, {
        'dataset': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'pairs': len(records),
        'contexts': total,
        'categories': dict(sorted(categories.items())),
        'context_cues': dict(sorted(cues.items())),
        'targets': dict(sorted(targets.items())),
        'event_words_min': min(word_lengths),
        'event_words_max': max(word_lengths),
        'identical_event_text_in_every_pair': True,
        'event_text_only_accuracy_ceiling_on_complete_balanced_pairs': ceiling,
        'ceiling_note': 'Structural bound for a deterministic predictor receiving only event text, without pair labels, IDs or other metadata; not a measured model result.',
        'exact_normalized_event_overlap': overlaps,
        'human_review': 'pending',
        'audio_rendering': 'not_performed',
        'model_inference': 'not_performed',
    }


def export_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ['event_id', 'category', 'context_cue', 'event_text', 'assistant_name', 'user_name', 'third_party_name',
              'third_party_relation', 'assistant_context', 'assistant_rationale', 'third_party_context',
              'third_party_rationale', 'review_status', 'human_review_notes']
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            names = {'assistant': row['assistant_name'], 'user': row['user_name'], 'third_party': row['third_party']['name']}

            def transcript(kind):
                return '\n'.join(f"{names[t['speaker']]} ({t['speaker']}): {t['text']}" for t in row['contexts'][kind]['turns'])

            writer.writerow({
                'event_id': row['event_id'], 'category': row['category'], 'context_cue': row['context_cue'],
                'event_text': row['texts']['interrupt'], 'assistant_name': row['assistant_name'], 'user_name': row['user_name'],
                'third_party_name': row['third_party']['name'], 'third_party_relation': row['third_party']['relation'],
                'assistant_context': transcript('interrupt'), 'assistant_rationale': row['contexts']['interrupt']['rationale'],
                'third_party_context': transcript('side_talk_plain'),
                'third_party_rationale': row['contexts']['side_talk_plain']['rationale'],
                'review_status': row['review_status'], 'human_review_notes': '',
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'synth/events/ambiguity_c1_v0.jsonl')
    parser.add_argument('--references', type=Path, default=ROOT, help='checkout containing the existing event files')
    parser.add_argument('--csv', type=Path, help='export paired contexts for spreadsheet review')
    parser.add_argument('--report', type=Path, help='write the validation report as JSON')
    args = parser.parse_args()
    records, report = check(args.data, args.references)
    if args.csv:
        export_csv(args.csv, records)
    text = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
