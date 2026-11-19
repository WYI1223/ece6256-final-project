#!/usr/bin/env python3
"""Rebuild C5's three figures from committed dialogue-test results.

No inference, ASR, API calls, or GPU work is performed. The main response table
is independently checked against per-clip labels and validity CSVs. Gate results
are the reported, rounded measurements; probe AUCs retain CSV precision.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

# Headless rendering and a writable font cache on machines without a GUI.
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'ece6256-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARMS = ['int', 'st_unrelated', 'st_related', 'st_unrelated+r_far', 'st_related+r_far']
RUNS = [
    ('Moshi, default', 'Moshi / Default', 'moshi_default', 'default'),
    ('Moshi, spoken instruction', 'Moshi / Spoken instruction', 'moshi_I1', 'I1'),
    ('PersonaPlex, default prompt', 'PersonaPlex / Default prompt', 'personaplex_default', 'pp_default'),
    ('PersonaPlex, prompt + instruction', 'PersonaPlex / Text instruction', 'personaplex_sys', 'pp_sys'),
    ('Gemini 3.8 Live, default', 'Gemini 3.8 Live / Default', 'gemini_live38_default', 'gemini/dlg_v1_live38_default'),
    ('Gemini 3.8 Live, spoken instruction', 'Gemini 3.8 Live / Spoken instruction', 'gemini_live38_I1', 'gemini/dlg_v1_live38_I1'),
    ('Gemini 3.8 Live, system instruction', 'Gemini 3.8 Live / System instruction', 'gemini_live38_sys', 'gemini/dlg_v1_live38_sys'),
    ('Gemini 3.8 Live Extended Thinking (high), default', 'Gemini 3.8 Live Thinking (high) / Default', 'gemini_think38h_default', 'gemini/dlg_v1_think38h_default'),
    ('Gemini 3.8 Live Extended Thinking (high), system instruction', 'Gemini 3.8 Live Thinking (high) / System instruction', 'gemini_think38h_sys', 'gemini/dlg_v1_think38h_sys'),
]
BLUE, ORANGE, GREEN, GRAY = '#176B91', '#D97930', '#36866D', '#8B929B'


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def tables(path):
    groups, current = [], []
    for line in path.read_text(encoding='utf-8').splitlines() + ['']:
        if line.startswith('|'):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if not all(re.fullmatch(r':?-+:?', c) for c in cells):
                current.append(cells)
        elif current:
            groups.append(current)
            current = []
    return groups


def main_responses(root, sources):
    base = root / 'pace/results/dialogue/v1'
    table_path = base / 'labels/main_table.md'
    sources.add(table_path)
    report = next(t for t in tables(table_path) if t[0][:2] == ['system, condition', 'interruption'])
    reported = {r[0]: r for r in report[1:]}
    need(set(reported) == {r[0] for r in RUNS}, 'Main table systems changed: update the run mapping before plotting.')
    result = []
    for title, display, label_dir, check_dir in RUNS:
        check_path = base / check_dir / 'clip_checks.csv'
        sources.add(check_path)
        checks = load_csv(check_path)
        need(len({(r['arm'], r['n']) for r in checks}) == len(checks), f'Duplicate validity rows: {check_path}')
        valid = {(r['arm'], r['n']): r['valid'] == '1' for r in checks}
        votes = defaultdict(list)
        files = sorted((base / 'labels' / label_dir).glob('behavior.*.csv'))
        need(len(files) == int(reported[title][6]) == 2, f'Expected two judges matching the main table: {title}')
        for path in files:
            sources.add(path)
            seen = set()
            for r in load_csv(path):
                key = r['arm'], r['n']
                need(key not in seen, f'Duplicate label: {path} {key}')
                seen.add(key)
                need(not r.get('error') and r['label'] in {'RESPOND', 'CONTINUE', 'STOP', 'CLARIFY', 'OTHER'}, f'Invalid label: {path} {key}')
                need(key in valid, f'Label has no validity row: {path} {key}')
                if valid[key]:
                    votes[key].append(float(r['label'] == 'RESPOND'))
        need(all(len(v) == len(files) for v in votes.values()), f'Missing judge vote: {title}')
        for j, arm in enumerate(ARMS, 1):
            scores = [sum(v) / len(v) for (a, _), v in votes.items() if a == arm]
            need(bool(scores), f'No valid clips: {title} {arm}')
            rate = 100 * sum(scores) / len(scores)
            match = re.fullmatch(r'(\d+) \((\d+)\)', reported[title][j])
            need(match is not None, f'Unrecognized main-table cell: {reported[title][j]}')
            pct, n = map(int, match.groups())
            need(len(scores) == n and f'{rate:.0f}' == str(pct), f'Raw votes disagree with main table: {title} {arm}')
            result.append({'system': title, 'display': display, 'arm': arm, 'respond_pct': rate,
                           'reported_pct': pct, 'valid_clips': n, 'judge_files': len(files)})
    need(len(result) == 45, 'Expected nine systems/conditions times five event cells.')
    return result


def gate_results(root, sources):
    result = []
    for branch in ['online', 'ideal']:
        path = root / f'pace/results/dialogue/gate_v1/full/gate_table_{branch}.md'
        sources.add(path)
        text = path.read_text(encoding='utf-8')
        need('measured (branch B judged)' in text, f'Gate table is not measured: {path}')
        nmatch = re.search(r'(\d+) scripts valid in every event cell', text)
        need(nmatch is not None, f'Missing gate sample size: {path}')
        table = next(t for t in tables(path) if t[0][0] == 'gate rule')
        for row in table[1:]:
            name = row[0]
            if name == 'no gate (branch A)':
                rule, threshold = 'none', ''
            elif name.startswith('probe gate, threshold '):
                rule, threshold = 'probe', float(name.rsplit(' ', 1)[1])
            elif name == 'oracle gate':
                rule, threshold = 'oracle', ''
            elif name.startswith('shuffled probe scores, threshold 0 '):
                rule, threshold = 'shuffled', 0.0
            elif name.startswith('text gate ('):
                rule, threshold = 'text', 0.0
            else:
                raise ValueError(f'Unknown gate rule: {name}')
            m = re.fullmatch(r'([+-]?\d+) \[([+-]?\d+), ([+-]?\d+)\]', row[6])
            need(m is not None, f'Invalid separation interval: {row[6]}')
            point, lo, hi = map(float, m.groups())
            need(lo <= point <= hi, f'Invalid gate CI: {name}')
            cells = dict(zip(ARMS, map(float, row[1:6])))
            need(all(0 <= c <= 100 for c in cells.values()), f'Invalid gate response rate: {name}')
            result.append({'branch': branch, 'rule': rule, 'rule_description': name, 'threshold': threshold,
                           'exploratory_threshold': rule == 'probe' and threshold != 0,
                           'valid_scripts': int(nmatch.group(1)), **cells,
                           'separation_pp': point, 'ci_low_pp': lo, 'ci_high_pp': hi})
    for branch in ['online', 'ideal']:
        keep = [r for r in result if r['branch'] == branch and not r['exploratory_threshold']]
        need(len(keep) == 5 and {r['rule'] for r in keep} == {'none', 'probe', 'oracle', 'shuffled', 'text'}, 'Missing primary gate rule.')
    need(len({r['valid_scripts'] for r in result}) == 1, 'Gate sample sizes differ; update the figure before combining.')
    return result


def probe_results(root, sources):
    path = root / 'pace/results/dialogue/probe_v1/probe_auc.csv'
    sources.add(path)
    result = []
    for r in load_csv(path):
        row = dict(r)
        for k in ['layer', 'n_train', 'n_test']:
            row[k] = int(row[k])
        for k in set(row) - {'layer', 'feature', 'n_train', 'n_test'}:
            row[k] = float(row[k])
            need(np.isfinite(row[k]) and 0 <= row[k] <= 1, f'Invalid probe metric: {k}')
        for group in ['all', 'related', 'unrelated']:
            need(row[f'lo_{group}'] <= row[f'auc_{group}'] <= row[f'hi_{group}'], 'Invalid probe confidence interval.')
        result.append(row)
    keys = {(r['layer'], r['feature']) for r in result}
    expected = {(layer, feat) for layer in [8, 16, 24, 31] for feat in ['end-6', 'end+0', 'end+3', 'end+6', 'end+12', 'mean', 'ctrl start+3']}
    need(len(result) == len(keys) and keys == expected, 'Probe layer/feature grid changed; update the figure.')
    need({(r['n_train'], r['n_test']) for r in result} == {(450, 180)}, 'Probe split changed; update the captions.')
    return result


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
                         'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white'})


def save(fig, out, name):
    for fmt in ['png', 'pdf']:
        metadata = {'Creator': 'ECE6256 C5 plotting script', 'CreationDate': None, 'ModDate': None} if fmt == 'pdf' else {'Software': 'ECE6256 C5 plotting script'}
        fig.savefig(out / f'{name}.{fmt}', dpi=240, metadata=metadata)
    plt.close(fig)


def plot_responses(rows, out):
    data = np.array([[r['respond_pct'] for r in rows if r['system'] == spec[0]] for spec in RUNS])
    ns = np.array([[r['valid_clips'] for r in rows if r['system'] == spec[0]] for spec in RUNS])
    fig, ax = plt.subplots(figsize=(11.5, 8.4))
    fig.subplots_adjust(left=.31, right=.88, top=.77, bottom=.13)
    im = ax.pcolormesh(np.arange(6) - .5, np.arange(10) - .5, data,
                       vmin=0, vmax=100, cmap='Blues', shading='flat')
    ax.set_xlim(-.5, 4.5)
    ax.set_ylim(8.5, -.5)
    ax.set_xticks(range(5), ['Interruption\n(addressed)', 'Unrelated\nside-talk', 'Related\nside-talk', 'Unrelated +\nother replies', 'Related +\nother replies'])
    ax.xaxis.tick_top()
    ax.tick_params(axis='both', length=0, pad=9)
    ax.set_yticks(range(9), [s[1].replace(' / ', '\n') for s in RUNS], fontsize=11)
    for i in range(9):
        for j in range(5):
            ax.text(j, i, f'{data[i, j]:.0f}%\n(n={ns[i, j]})', ha='center', va='center', fontsize=10,
                    color='white' if data[i, j] >= 59 else '#15324A')
    for y in [1.5, 3.5, 6.5]:
        ax.axhline(y, color='white', lw=3)
    ax.axvline(.5, color='white', lw=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes([.905, .20, .014, .48])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 25, 50, 75, 100])
    cb.set_label('Responded to event (%)', labelpad=12)
    cb.outline.set_visible(False)
    fig.text(.05, .94, 'Response to addressed and third-party speech', fontsize=19, weight='bold', color='#183247')
    fig.text(.05, .895, 'Dialogue test v1 | 60 scripts | mean of two judge labels on valid clips', fontsize=11, color='#52616C')
    fig.text(.31, .825, 'Desired: higher in the first column; lower in the four side-talk columns.', fontsize=10, color='#52616C')
    fig.text(.05, .045, 'Each cell shows the response rate and valid-clip count. A refusal also counts as a response to the event.\n'
             'Valid subsets differ by condition; these are descriptive rates, not paired significance tests across systems.\n'
             'Gemini Thinking uses a 0.5 s answer-to-event hold; the other systems use 1.0 s.',
             fontsize=9, color='#52616C', linespacing=1.6)
    save(fig, out, '01_model_responses')


def plot_gates(rows, out):
    by = {(r['branch'], r['rule']): r for r in rows if not r['exploratory_threshold']}
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7.3), gridspec_kw={'width_ratios': [1, 1.18]})
    fig.subplots_adjust(left=.07, right=.97, bottom=.30, top=.76, wspace=.43)
    rules = ['none', 'probe', 'text', 'oracle']
    x = np.arange(len(rules))
    for dx, arm, color, label in [(-.19, 'int', GREEN, 'Interruption (higher desired)'), (.19, 'st_related', ORANGE, 'Related side-talk (lower desired)')]:
        vals = [by['online', rule][arm] for rule in rules]
        bars = left.bar(x + dx, vals, .35, color=color, label=label, zorder=3)
        left.bar_label(bars, labels=[f'{v:.0f}%' for v in vals], padding=4, fontsize=10)
    left.set_xticks(x, ['No gate', 'Probe gate', 'Words only', 'Oracle'])
    left.set_ylim(0, 110)
    left.set_yticks([0, 25, 50, 75, 100])
    left.set_ylabel('Responded to event (%)')
    left.set_title('(A) Online replay: two event cells', loc='left', pad=18, weight='bold')
    left.grid(axis='y', color='#E3E8EC', zorder=0)
    left.legend(loc='upper left', bbox_to_anchor=(-.02, -.17), frameon=False, fontsize=9)
    order = ['none', 'probe', 'text', 'oracle', 'shuffled']
    labels = ['No gate', 'Probe gate', 'Words only', 'Oracle labels', 'Shuffled probe']
    yy = np.arange(5)
    for branch, offset, color, marker, label in [('online', -.13, BLUE, 'o', 'Online replay'), ('ideal', .13, GRAY, 's', 'Ideal replay (reference)')]:
        points = [by[branch, rule] for rule in order]
        means = np.array([r['separation_pp'] for r in points])
        lo = np.array([r['ci_low_pp'] for r in points])
        hi = np.array([r['ci_high_pp'] for r in points])
        right.errorbar(means, yy + offset, xerr=np.vstack([means - lo, hi - means]), fmt=marker,
                       color=color, ecolor=color, capsize=3, markersize=6, lw=1.5, label=label, zorder=3)
        for value, y in zip(means, yy + offset):
            right.annotate(f'{value:+.0f}', (value, y), xytext=(4, 5 if branch == 'online' else -12),
                           textcoords='offset points', color=color, fontsize=9)
    right.set_yticks(yy, labels)
    right.invert_yaxis()
    right.set_ylim(4.65, -.5)
    right.set_xlim(-12, 94)
    right.axvline(0, color='#BAC3CB', lw=1)
    right.grid(axis='x', color='#E3E8EC', zorder=0)
    right.set_xlabel('Separation (percentage points)')
    right.set_title('(B) All four side-talk cells; 95% intervals', loc='left', pad=18, weight='bold')
    right.legend(loc='upper left', bbox_to_anchor=(-.02, -.17), frameon=False, fontsize=9)
    n = rows[0]['valid_scripts']
    fig.text(.06, .94, 'Using the addressee signal changes the response', fontsize=19, weight='bold', color='#183247')
    fig.text(.06, .89, f'Measured gate results | {n} scripts valid in all event cells | probe threshold fixed at 0', fontsize=11, color='#52616C')
    fig.text(.06, .065, 'Separation = interruption response minus the mean of four side-talk response rates; intervals use script-paired bootstrap.\n'
             'Online replay preserves speech produced before the decision. Both modes use known event boundaries; ideal replay is a reference.\n'
             'Reported rates and intervals are rounded. The exploratory threshold -2 is exported to CSV but omitted from this figure.',
             fontsize=9, color='#52616C', linespacing=1.6)
    save(fig, out, '02_gate_comparison')


def plot_probe(rows, out):
    by = {(r['layer'], r['feature']): r for r in rows}
    layers = [8, 16, 24, 31]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 7.1))
    fig.subplots_adjust(left=.07, right=.97, bottom=.32, top=.76, wspace=.24)
    for feat, name, color, marker in [('mean', 'Mean over event', BLUE, 'o'), ('end+0', 'Single frame at event end', GREEN, 's'), ('ctrl start+3', 'Early shared-opening control', GRAY, '^')]:
        rr = [by[layer, feat] for layer in layers]
        means = np.array([r['auc_all'] for r in rr])
        low, high = np.array([r['lo_all'] for r in rr]), np.array([r['hi_all'] for r in rr])
        left.errorbar(layers, means, yerr=np.vstack([means - low, high - means]), color=color, marker=marker,
                      capsize=3, lw=1.8, label=name, markersize=5)
    left.set_xticks(layers)
    left.set_xlabel('Moshi transformer layer')
    left.set_ylabel('Addressee decoding AUC')
    left.set_title('(A) Where the information is readable', loc='left', weight='bold', pad=17)
    left.legend(loc='upper left', bbox_to_anchor=(-.02, -.16), frameon=False, fontsize=9)
    features, times = ['end-6', 'end+0', 'end+3', 'end+6', 'end+12'], [-.48, 0, .24, .48, .96]
    for layer, color, marker in zip(layers, [ORANGE, BLUE, GREEN, '#8657A5'], ['^', 'o', 's', 'D']):
        rr = [by[layer, feat] for feat in features]
        means = [r['auc_all'] for r in rr]
        right.plot(times, means, color=color, marker=marker, lw=1.8, markersize=5, label=f'Layer {layer}')
        right.fill_between(times, [r['lo_all'] for r in rr], [r['hi_all'] for r in rr], color=color, alpha=.09, linewidth=0)
    right.axvline(0, color='#BAC3CB', lw=1)
    right.set_xticks(times, ['-0.48', '0', '+0.24', '+0.48', '+0.96'])
    right.set_xlabel('Single-frame time relative to event end (s)')
    right.set_title('(B) Single-frame probes around the event end', loc='left', weight='bold', pad=17)
    right.legend(loc='upper left', bbox_to_anchor=(-.02, -.16), ncol=2, frameon=False, fontsize=9)
    for ax in [left, right]:
        ax.set_ylim(.35, 1.025)
        ax.set_yticks([.4, .5, .6, .7, .8, .9, 1.0])
        ax.axhline(.5, color='#A2AAB2', ls='--', lw=1)
        ax.grid(axis='y', color='#E3E8EC')
    fig.text(.06, .94, 'Addressee information is readable inside Moshi', fontsize=19, weight='bold', color='#183247')
    fig.text(.06, .89, '450 training clips | 180 test clips from 60 scripts | 95% bootstrap intervals over scripts', fontsize=11, color='#52616C')
    fig.text(.06, .055, 'AUC measures decoding of the intended addressee, not the assistant\'s response accuracy. Dashed line: chance AUC 0.5.\n'
             'The event mean uses the full event; it is not an early online decision. Frame spacing is 80 ms. Shading in (B): 95% intervals.',
             fontsize=9, color='#52616C', linespacing=1.6)
    save(fig, out, '03_probe_auc')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT, help='repository with the committed input results')
    ap.add_argument('--out', type=Path, default=None, help='output directory; default pace/results/figures/c5')
    args = ap.parse_args()
    root = args.root.resolve()
    out = args.out.resolve() if args.out else root / 'pace/results/figures/c5'
    sources = set()
    responses = main_responses(root, sources)
    gates = gate_results(root, sources)
    probes = probe_results(root, sources)
    out.mkdir(parents=True, exist_ok=True)
    style()
    plot_responses(responses, out)
    plot_gates(gates, out)
    plot_probe(probes, out)
    for filename, rows in [('model_responses.csv', responses), ('gate_results.csv', gates), ('probe_auc.csv', probes)]:
        write_csv(out / filename, rows)
    rel_sources = sorted(str(p.relative_to(root)) for p in sources)
    try:
        revision = subprocess.check_output(['git', '-C', str(root), 'log', '-1', '--format=%H', '--', *rel_sources], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        revision = None
    report = {
        'task': 'C5 result figures', 'scope': 'Plotting existing results; no new model runs.',
        'source_revision': revision,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'versions': {'matplotlib': matplotlib.__version__, 'numpy': np.__version__},
        'checks': {'raw_main_cells_matching_report': len(responses), 'gate_rows': len(gates), 'probe_rows': len(probes),
                   'paired_gate_scripts': gates[0]['valid_scripts'], 'all_sources_validated': True},
        'source_sha256': {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in rel_sources},
        'outputs': [f'{stem}.{fmt}' for stem in ['01_model_responses', '02_gate_comparison', '03_probe_auc'] for fmt in ['png', 'pdf']],
    }
    (out / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Checked {len(responses)} raw response cells, {len(gates)} gate rows and {len(probes)} probe rows.')
    print(f'Wrote three figures (PNG + PDF), three data CSVs and manifest.json to {out}')


if __name__ == '__main__':
    main()
