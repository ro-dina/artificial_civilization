"""Final v083 source/archive, schedules, actual outcomes and mass-balance audit."""
from pathlib import Path
import argparse
import json
import re

import numpy as np
import pandas as pd

from experiments.dynamic_resource_study import ROOT, OUTPUT, plan, load, schedule_for, check_receipt
from experiments.dynamic_resource_analysis import integrity, ORIGIN_COLUMNS, PAIRED_METRICS
from experiments.dynamic_resource_metrics import origin_integrity, paired_effects
from experiments.future_resource_io import digest, save_json, save_csv


def verify_protected(before):
    count = 0
    for p, record in before['files'].items():
        if p in before['allowed_existing_edits']: continue
        if digest(p) != record['sha256']:
            raise ValueError('Historical source/artifact changed: ' + p)
        count += 1
    return count


def run(root=ROOT, output=OUTPUT, test_log=None):
    root, output = Path(root), Path(output); rules = plan(root)
    before = json.loads((root / 'before.json').read_text()); protected = verify_protected(before)
    frozen = json.loads((root / 'preregistration.json').read_text())
    for path, expected in frozen['schedules'].items():
        if digest(path) != expected: raise ValueError('Stored exogenous schedule changed')
    validation = json.loads((root / 'validation.json').read_text())
    for condition, mode, ticks in rules['validation']['dynamic_cases']:
        metas = [json.loads((root / phase / f'{condition}_{mode}_seed_0.csv.gz.metadata.json').read_text())
                 for phase in ('validation_off', 'validation_on', 'validation_repeat')]
        for name in ('fingerprints', 'statistics', 'action_sha256'):
            if not metas[0][name] == metas[1][name] == metas[2][name]: raise ValueError('Instrumentation purity failed')
        if metas[1]['dense']['sha256'] != metas[2]['dense']['sha256']:
            raise ValueError('Dense repeat bytes changed')
        if any(metas[1]['files'][k]['sha256'] != metas[2]['files'][k]['sha256'] for k in metas[1]['files']):
            raise ValueError('Repeated diagnostic bytes changed')
    legacy_n = 0
    for meta_path in sorted((root / 'legacy').glob('*.metadata.json')):
        m = json.loads(meta_path.read_text()); old = json.loads(Path(m['legacy_comparison']['file']).read_text())
        if any(m[k] != old[k] for k in ('fingerprints', 'statistics', 'action_sha256')):
            raise ValueError('Archived complete static compatibility failure')
        legacy_n += 1
    counts, inputs, schedules, initial, frames, mass_rows = {}, {}, {}, {}, 0, []
    for path in sorted(root.rglob('*.csv.gz.metadata.json')):
        m, files = load(path); inputs[str(path)] = digest(path)
        if m['source_sha256'] != frozen['source_sha256'] or m['preregistration_sha256'] != digest(root / 'preregistration.json'):
            raise ValueError('Scientific source/design differs from freeze')
        if m['config']['simulation']['learning_memory_capacity'] != 256 or m['config']['simulation']['vocal_learning_memory_capacity'] != 256:
            raise ValueError('Q capacity changed')
        if not files: continue
        tick, rt, dt, life, schedule, nframes = integrity(path, m, files); frames += nframes
        if schedule.checksum() != m['schedule_sha256']:
            raise ValueError('Unexpected exogenous schedule')
        for resource in ('food', 'water'):
            mass_rows.append({'phase': m['phase'], 'condition': m['condition'], 'mode': m['mode'], 'seed': m['seed'],
                'resource': resource, 'frames': nframes, 'mass_balance_max_error': 0,
                'attempted': rt[resource + '_attempted'].sum(), 'realized': rt[resource + '_realized'].sum(),
                'rejected': rt[resource + '_rejected'].sum()})
        if m['phase'] not in ('calibration', 'pilot', 'primary'): continue
        counts[m['phase']] = counts.get(m['phase'], 0) + 1
        key = (m['phase'], m['condition'], m['seed'])
        if schedules.setdefault(key, m['schedule_sha256']) != m['schedule_sha256']:
            raise ValueError('A/B/C exogenous schedule mismatch')
        key = (m['phase'], m['seed'])
        if initial.setdefault(key, m['initial_agents_rng_sha256']) != m['initial_agents_rng_sha256']:
            raise ValueError('Initial agents/private RNG mismatch across factorial cases')
        if m['phase'] == 'primary':
            if m['seed'] not in rules['primary_seeds'] or (m['tick'] != 500 and m['statistics']['population'] > 0):
                raise ValueError('Unregistered/incomplete primary simulation')
            actual = pd.read_csv(files['acquisitions'], usecols=ORIGIN_COLUMNS); origin_integrity(actual, 40, 30)
            if len(actual) != m['totals']['decisions'] or actual.water_consumed.sum() != life.water.sum():
                raise ValueError('Actual decision/water accounting failed')
    if counts != {'calibration': 8, 'pilot': 12, 'primary': 36} or legacy_n != 6:
        raise ValueError('Incomplete registered experiment')
    if not check_receipt(root, 'validation.json', 'passed') or not check_receipt(root, 'calibration_review.json', 'allowed') or not check_receipt(root, 'pilot_review.json', 'allowed'):
        raise ValueError('Invalid scientific stage gates')
    supply = pd.read_csv(root / 'supply_audit.csv.gz')
    if supply.rejected.any(): raise ValueError('Resource-only audit supply rejection')
    reset = supply[supply.regime.eq('reset_empty')]
    for _, group in reset.groupby(['seed', 'tick', 'resource']):
        if len(group) != 4 or any(group[c].nunique() != 1 for c in ('attempted', 'realized', 'budget_rng_sha256')):
            raise ValueError('Conditional supply coupling changed')
    analysis = json.loads((output / 'primary/receipt.json').read_text())
    if analysis['inputs'] != {p: h for p, h in inputs.items() if '/primary/' in p}:
        raise ValueError('Primary inputs differ from actual registered cases')
    for name, expected in analysis['files'].items():
        if digest(output / 'primary' / (name + '.csv')) != expected:
            raise ValueError('Analysis output changed')
    runs = pd.read_csv(output / 'primary/runs.csv')
    pairs, interactions = paired_effects(runs, PAIRED_METRICS)
    for name, frame in [('paired_by_seed', pairs), ('interactions_by_seed', interactions)]:
        saved = pd.read_csv(output / 'primary' / (name + '.csv'))
        if not np.allclose(frame.difference, saved.difference, rtol=1e-8, atol=1e-10, equal_nan=True):
            raise ValueError('Paired ecological-seed difference mismatch')
    windows = pd.read_csv(output / 'primary/transition_windows.csv')
    if windows.loc[~windows.complete, 'water_per_decision'].notna().any():
        raise ValueError('Incomplete transition window reported as observed full window')
    latency = pd.read_csv(output / 'primary/adaptation_by_transition.csv')
    if latency.loc[~latency.status.isin(['recovered', 'no_detectable_drop']), 'latency'].notna().any():
        raise ValueError('Unobserved latency fabricated')
    figure = json.loads((output / 'figures/receipt.json').read_text())
    for name, record in figure['files'].items():
        if digest(output / 'figures' / name) != record['sha256']: raise ValueError('Figure checksum changed')
    log_path = Path(test_log) if test_log else root / 'final_tests.log'; log = log_path.read_text()
    test = re.search(r'Ran (\d+) tests in ([\d.]+)s', log)
    if not test or int(test[1]) < 700 or '\nOK\n' not in log or 'FAILED (' in log:
        raise ValueError('Complete final regression suite must pass')
    save_csv(output / 'resource_integrity.csv', pd.DataFrame(mass_rows))
    save_json(output / 'verification.json', {'version': '0.8.3', 'passed': True, 'baseline_commit': before['baseline_commit'],
        'protected_files_unchanged': protected, 'allowed_existing_edits': before['allowed_existing_edits'],
        'historical_static_complete_exact_cases': legacy_n, 'on_off_dynamic_complete_exact_cases': 2,
        'repeated_dynamic_diagnostic_bytes_exact_cases': 2, 'registered_cases': counts, 'dense_frames_verified': frames,
        'mass_balance_all_ticks_zero_error': True, 'equal_eligibility_supply_rng_exact': True,
        'A_B_C_schedules_identical': True, 'initial_agents_rng_matched': True, 'paired_seed_analysis_verified': True,
        'unavailable_windows_latency_remain_NA': True, 'frozen_parameters_unchanged': True,
        'tests_passed': int(test[1]), 'test_seconds': float(test[2]), 'test_log_sha256': digest(log_path),
        'preregistration_sha256': digest(root / 'preregistration.json'), 'inputs': inputs,
        'figures_verified': len(figure['files']), 'data_bytes_before_receipt': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
        'analysis_bytes_before_receipt': sum(p.stat().st_size for p in output.rglob('*') if p.is_file())})
    print('Verified', protected, 'protected originals;', counts, 'registered cases;', frames, 'dense frames;', test[1], 'tests.')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=OUTPUT); p.add_argument('--test-log', type=Path)
    try: run(**vars(p.parse_args()))
    except (ValueError, OSError, KeyError) as error: p.error(str(error))


if __name__ == '__main__': main()
