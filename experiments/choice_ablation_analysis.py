"""Report registered paired seed effects and verify independent run records."""
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import argparse
import csv
import json

from experiments.choice_ablation_study import ARMS, ROOT, case_path, check_probe, frozen_plan
from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.state_generalization_analysis import inspect_case

METRICS = {
    'water_per_1000': 1000, 'equal_agent_water_per_1000': 1000, 'drink_success_pct': 100,
    'founder_rmst': 1, 'founder_censored': 1, 'population': 1,
    'base_mean_occupancy': 1, 'residual_mean_occupancy': 1, 'total_mean_occupancy': 1,
    'base_evictions': 1, 'residual_evictions': 1, 'water_balance_consumed': 1,
    'food_balance_consumed': 1, 'water_regenerated': 1, 'food_regenerated': 1,
    'water_stock_final': 1, 'food_stock_final': 1,
}
CONTRASTS = (('B', 'B-choice-ablation'), ('B', 'A'))
T_CRITICAL = 2.7764451051977987


def save_table(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(values):
    n = len(values)
    average = mean(values) if n else None
    spread = stdev(values) if n > 1 else None
    margin = T_CRITICAL * spread / sqrt(n) if n == 5 else None
    return {'n': n, 'mean': average, 'sample_sd': spread, 'min': min(values, default=None),
            'max': max(values, default=None), 'positive': sum(v > 0 for v in values),
            'negative': sum(v < 0 for v in values), 'zero': sum(v == 0 for v in values),
            'ci95_low': average - margin if margin is not None else None,
            'ci95_high': average + margin if margin is not None else None}


def run(root, output):
    start = perf_counter()
    plan = frozen_plan(root)
    gate = json.loads((root / 'gate.json').read_text())
    prereg_sha = digest(root / 'preregistration.json')
    if not gate['passed'] or gate['preregistration_sha256'] != prereg_sha:
        raise ValueError('Short gate or protocol mismatch')
    verify_hashes(gate['inputs'])
    rules = plan['design']
    horizon = rules['ticks']
    if output.exists():
        raise ValueError('Refusing existing analysis output')
    runs, per_seed, summaries = [], [], []
    inputs, matches = {}, {}
    for seed, arm in product(rules['primary_seeds'], ARMS):
        p = case_path(root, 'primary', seed, arm)
        row, ticks, life, _, _ = inspect_case(p, root, horizon)
        meta = json.loads(p.read_text())
        expected_arch = 'Q1-choice-ablation' if arm == 'B-choice-ablation' else 'Q1'
        if (meta['seed'], meta['arm'], meta['choice_architecture'], meta['git_commit']) != (
                seed, arm, expected_arch, plan['git_commit']):
            raise ValueError('Unexpected experimental condition')
        marker = (meta['initial_agents_rng_sha256'], meta['fingerprints']['initial_ecology'], meta['schedule_sha256'])
        if matches.setdefault(seed, marker) != marker:
            raise ValueError('Initial agent, world, RNG or schedule mismatch within seed')
        if meta['probe_enabled'] != (arm != 'A'):
            raise ValueError('Wrong probe configuration')
        check_probe(meta, row)
        values = dict(row)
        values.update(arm=arm, water_per_1000=row['water_per_decision'] * 1000,
                      equal_agent_water_per_1000=row['equal_agent_water'] * 1000,
                      drink_success_pct=row['water_per_attempt'] * 100,
                      water_balance_consumed=row['water'], food_balance_consumed=int(life.food.sum()),
                      extinct=int(row['population'] == 0))
        for resource in ('food', 'water'):
            actual = int(ticks[resource + '_stock'].iloc[-1])
            regenerated = values[resource + '_regenerated']
            consumed = values[resource + '_balance_consumed']
            initial = meta['config']['initial_' + resource]
            attempted = int(ticks[resource + '_attempted'].sum())
            rejected = int(ticks[resource + '_rejected'].sum())
            if initial + regenerated - consumed != actual or attempted - rejected != regenerated:
                raise ValueError('Supply balance mismatch')
            values.update({resource + '_stock_final': actual, resource + '_initial': initial,
                           resource + '_attempted': attempted, resource + '_rejected': rejected})
        probe = meta['matched_probe']
        decisions = probe.get('decisions', 0)
        exploits = probe.get('exploitation', 0)
        tie_changes = probe.get('tie_set_changed', 0)
        choice_changes = probe.get('matched_choice_changed', 0)
        values.update(probe_decisions=decisions, probe_exploitation=exploits,
                      tie_set_changes=tie_changes if decisions else None,
                      matched_choice_changes=choice_changes if decisions else None,
                      tie_set_change_rate=tie_changes / decisions if decisions else None,
                      matched_choice_change_rate=choice_changes / decisions if decisions else None,
                      matched_exploit_change_rate=choice_changes / exploits if exploits else None)
        runs.append(values)
        inputs[str(p)] = digest(p)
        print('Verified', seed, arm, 'tick', row['tick'], flush=True)
    lookup = {(r['seed'], r['arm']): r for r in runs}
    for left, right in CONTRASTS:
        for metric in METRICS:
            values = []
            for seed in rules['primary_seeds']:
                a = lookup[seed, left]
                b = lookup[seed, right]
                v1, v2 = float(a[metric]), float(b[metric])
                missing = v1 != v1 or v2 != v2
                delta = None if missing else v1 - v2
                if delta is not None:
                    values.append(delta)
                per_seed.append({'contrast': f'{left} - {right}', 'metric': metric, 'seed': seed,
                                 'left': v1, 'right': v2, 'difference': delta, 'missing': missing,
                                 'left_decisions': a['decisions'], 'right_decisions': b['decisions'],
                                 'left_water': a['water'], 'right_water': b['water'],
                                 'left_attempts': a['drink_attempts'], 'right_attempts': b['drink_attempts']})
            summaries.append({'contrast': f'{left} - {right}', 'metric': metric,
                              'missing': len(rules['primary_seeds']) - len(values), **summarize(values)})
    output.mkdir(parents=True, exist_ok=False)
    save_table(output / 'runs.csv', runs)
    save_table(output / 'paired_by_seed.csv', per_seed)
    save_table(output / 'paired_summary.csv', summaries)
    outputs = {str(p): digest(p) for p in sorted(output.glob('*.csv'))}
    save_json(output / 'manifest.json', {'version': '0.8.5', 'implementation_commit': plan['git_commit'],
        'preregistration': str(root / 'preregistration.json'), 'preregistration_sha256': prereg_sha,
        'gate': str(root / 'gate.json'), 'gate_sha256': digest(root / 'gate.json'), 'tests': gate['suite_tests'],
        'seed_set': rules['primary_seeds'], 'case_count': len(runs), 'primary_metadata_sha256': inputs,
        'all_resource_ledgers_balanced': True, 'max_physical_rows': max(r['max_physical_rows'] for r in runs),
        'full_horizon_cases': sum(r['tick'] == horizon for r in runs), 'extinctions': sum(r['extinct'] for r in runs),
        'recorded_bytes': sum(r['recorded_bytes'] for r in runs), 'analysis_seconds': perf_counter() - start,
        'analysis_outputs_sha256': outputs})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=Path('analysis/choice_ablation_v085'))
    run(**vars(parser.parse_args()))
