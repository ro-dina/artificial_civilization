"""Verify frozen inputs, recordings, outcomes and rendered results for v084."""
from itertools import product
from pathlib import Path
from time import perf_counter
import argparse
import json
import re
import subprocess

import numpy as np
import pandas as pd

from experiments.dynamic_resource_verify import verify_protected
from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.state_generalization_analysis import contrasts
from experiments.state_generalization_study import (ARCHITECTURES, ROOT, OUTPUT,
    case_path, plan, read_case, schedule_for, peak)


def test_log(path, minimum):
    log = path.read_text()
    match = re.search(r'Ran (\d+) tests in ([\d.]+)s', log)
    if not match or int(match[1]) < minimum or '\nOK\n' not in log or 'FAILED (' in log:
        raise ValueError(f'Passing suite required: {path}')
    return {'count': int(match[1]), 'seconds': float(match[2]), 'sha256': digest(path)}


def verify(root=ROOT, output=OUTPUT):
    start = perf_counter()
    frozen = plan(root)
    verify_hashes(frozen['schedules'])
    prereg_sha = digest(root / 'preregistration.json')
    before = json.loads((root / 'before.json').read_text())
    count = verify_protected(before)
    baseline_tests = test_log(root / 'baseline_tests.log', 707)
    final_tests = test_log(root / 'final_tests.log', 723)
    synthetic_tests = test_log(root / 'synthetic_tests.log', 14)
    validation = json.loads((root / 'validation.json').read_text())
    if not validation['passed'] or validation['preregistration_sha256'] != prereg_sha:
        raise ValueError('Unverified historical or observer control')
    verify_hashes(validation['inputs'])
    for record in validation['comparisons']:
        ecology, mode = record['ecology'], record['mode']
        if 'exact_archive' in record:
            old = json.loads(Path(record['exact_archive']).read_text())
            current, _ = read_case(case_path(root, 'historical', ecology, 'Q0', mode, old['seed']))
            for key in ('fingerprints','action_sha256','statistics'):
                if current[key] != old[key]:
                    raise ValueError('Historical Q0 verification failed')
        else:
            cases = [read_case(case_path(root, phase, ecology, 'Q1', mode, 0))[0]
                for phase in ('observer_off','observer_on','observer_repeat')]
            for key in ('fingerprints','action_sha256','statistics'):
                if not cases[0][key] == cases[1][key] == cases[2][key]:
                    raise ValueError('Q1 observer verification failed')
            if cases[1]['files'] != cases[2]['files']:
                raise ValueError('Q1 byte replay verification failed')
    cases, outputs, runtime, initialized, a_controls = {}, {}, [], {}, {}
    for phase in ('calibration','pilot','primary'):
        spec = frozen['design'][phase]
        receipt = json.loads((output / phase / 'receipt.json').read_text())
        if not receipt['passed'] or receipt['preregistration_sha256'] != prereg_sha:
            raise ValueError('Unverified phase')
        verify_hashes(receipt['inputs'])
        verify_hashes(receipt['outputs'])
        outputs.update(receipt['outputs'])
        phase_cases = product(frozen['design']['ecologies'], ARCHITECTURES, spec['modes'], spec['seeds'])
        expected = set()
        for ecology, architecture, mode, seed in phase_cases:
            path = case_path(root, phase, ecology, architecture, mode, seed)
            expected.add(str(path))
            meta, files = read_case(path)
            if meta['preregistration_sha256'] != prereg_sha or (meta['ecology'],meta['architecture'],meta['mode'],meta['seed']) != (ecology,architecture,mode,seed):
                raise ValueError('Case configuration mismatch')
            if meta['schedule_sha256'] != schedule_for(seed, ecology).checksum():
                raise ValueError('Schedule verification failed')
            mark = (meta['initial_agents_rng_sha256'], meta['fingerprints']['initial_ecology'], meta['schedule_sha256'])
            if initialized.setdefault((phase, ecology, seed), mark) != mark:
                raise ValueError('Matched initialization verification failed')
            max_rows = int(pd.read_csv(files['ticks'], usecols=['max_physical_rows']).max_physical_rows.max())
            if max_rows > 256:
                raise ValueError('Case exceeded capacity')
            if mode == 'A':
                proof = (meta['action_sha256'], meta['statistics'])
                if a_controls.setdefault((phase, ecology, seed), proof) != proof:
                    raise ValueError('A changed behavior between architectures')
            cases[str(path)] = {'metadata_sha256': digest(path), 'schedule_sha256': meta['schedule_sha256'],
                'action_sha256': meta['action_sha256'], 'fingerprints': meta['fingerprints'],
                'max_physical_rows': max_rows, 'tick': meta['tick']}
            runtime.append({'phase':phase, 'case':str(path), **meta['runtime'],
                            'file_bytes':sum(item['bytes'] for item in meta['files'].values())})
        if expected != set(receipt['inputs']) or receipt['cases'] != len(expected):
            raise ValueError('Phase case set differs from frozen design')
    primary = output / 'primary'
    runs = pd.read_csv(primary / 'runs.csv')
    saved = pd.read_csv(primary / 'paired_by_seed.csv')
    independent = contrasts(runs)
    if not np.allclose(saved.difference, independent.difference, atol=1e-9, rtol=1e-8, equal_nan=True):
        raise ValueError('Paired effects disagree with seed-level results')
    replay = json.loads((output / 'replay_receipt.json').read_text())
    if not replay['passed']:
        raise ValueError('Missing fixed-experience replay verification')
    verify_hashes({**replay['inputs'], **replay['sources'], replay['table']:replay['sha256']})
    figures = json.loads((output / 'figures/receipt.json').read_text())
    verify_hashes({**figures['inputs'], **figures['sources'], **figures['files']})
    if len(figures['files']) != 14:
        raise ValueError('Missing primary figures')
    verify_path = output / 'verification.json'
    save_json(verify_path, {'passed': True, 'baseline_commit': before['baseline_commit'],
        'protected_files_verified': count, 'baseline_inventory_sha256': digest(root / 'before.json'),
        'historical_source_hashes': {p:r['sha256'] for p,r in before['files'].items() if p.endswith('.py')},
        'baseline_tests': baseline_tests, 'final_tests': final_tests, 'synthetic_tests_before_runs': synthetic_tests,
        'new_tests': final_tests['count'] - baseline_tests['count'], 'preregistration_sha256': prereg_sha,
        'frozen_source_hashes': frozen['sources'], 'schedule_files': frozen['schedules'],
        'validation': validation, 'cases': cases, 'runtime_by_case': runtime, 'primary_cases': len(runs),
        'primary_complete_500_ticks': int(runs.tick.eq(500).sum()), 'primary_extinct': int(runs.population.eq(0).sum()),
        'maximum_q1_rows': int(runs.loc[runs.architecture.eq('Q1'), 'max_physical_rows'].max()),
        'a_controls_trajectory_equal': len(a_controls), 'analysis_outputs': outputs,
        'replay_sha256': replay['sha256'], 'figures': figures['files'],
        'wall_seconds': perf_counter()-start, 'peak_bytes': peak()})
    tracked = [Path(p) for p in subprocess.check_output(['git','ls-files','--modified','--others','--exclude-standard'],
                                                      text=True).splitlines()]
    artifacts = [p for directory in (root,output) for p in directory.rglob('*') if p.is_file() and p.name != '.DS_Store']
    files = {str(p): {'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(set(tracked+artifacts))}
    save_json(output / 'study_manifest.json', {'version':'0.8.4','verification_sha256':digest(verify_path),
        'preregistration_sha256':prereg_sha, 'files':files,
        'total_bytes_by_output': {str(directory):sum(v['bytes'] for p,v in files.items() if p.startswith(str(directory)+'/'))
                                  for directory in (root,output)}})
    print('Verified', count, 'protected files,', len(runs), 'primary cases,', final_tests['count'], 'tests.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    verify(**vars(parser.parse_args()))
