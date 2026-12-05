"""Quantify control validity without selecting on ecological outcomes."""
from itertools import product
from math import log
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from experiments.future_resource_io import digest, save_csv, save_json, verify_hashes
from experiments.social_sham_study import ROOT, count_transitions, plan
from experiments.state_generalization_analysis import inspect_case

OUTPUT = Path('analysis/social_sham_v086')


def audit_case(path, root, horizon):
    record, ticks, _, _, _ = inspect_case(path, root, horizon)
    meta = json.loads(path.read_text())
    if record['tick'] != horizon:
        raise ValueError('Pilot follow-up incomplete')
    folder = path.parent
    verify_hashes({str(folder/'inputs.csv.gz'):meta['inputs_sha256']})
    joined = pd.read_csv(folder/'decisions.csv.gz', usecols=[
        'sequence','tick','agent_id','own_index','base_id','b_token','water_here'])
    actual = pd.read_csv(folder/'inputs.csv.gz')
    if not actual.sequence.equals(joined.sequence):
        raise ValueError('Incomplete or misaligned effective token record')
    joined['used'] = actual.used_token
    for column in ['b_token','used']:
        if not pd.api.types.is_integer_dtype(joined[column]) or not joined[column].between(0,10).all():
            raise ValueError('Invalid B token')
    if meta['arm'] == 'B' and not joined.used.equals(joined.b_token):
        raise ValueError('Ordinary B used a substituted token')
    catalog = pd.read_csv(folder/'states.csv.gz')
    if catalog.base_id.duplicated().any():
        raise ValueError('Duplicate original state catalog keys')
    water_dirs = {i: tuple(json.loads(k)[5:7])
                  for i,k in zip(catalog.base_id,catalog.key_json)}
    if not joined.base_id.isin(water_dirs).all():
        raise ValueError('Missing original state record')
    joined['water_direction'] = joined.base_id.map({k: str(v) for k,v in water_dirs.items()})
    return meta, record, joined


def corrected_mi(tokens, context):
    counts = pd.crosstab(tokens,context).to_numpy(dtype=float)
    n = counts.sum()
    if not n:
        return np.nan
    joint = counts / n
    independent = joint.sum(axis=1)[:,None] * joint.sum(axis=0)
    observed = joint > 0
    mi = (joint[observed] * np.log2(joint[observed] / independent[observed])).sum()
    return float(max(0, mi - (counts.shape[0]-1)*(counts.shape[1]-1)/(2*n*log(2))))


def frequencies(tokens):
    return np.bincount(tokens[tokens.gt(0)], minlength=11)[1:]


def temporal(frame, column):
    own = frame[['agent_id','own_index',column]].rename(columns={column:'b_token'})
    return count_transitions(own).to_numpy()[1:]


def tv(a, b):
    if not a.sum() or not b.sum():
        return np.nan
    return float(np.abs(a/a.sum() - b/b.sum()).sum()/2)


def lag1(counts):
    return float(counts.trace()/counts.sum()) if counts.sum() else np.nan


def analyze(root, output):
    if output.exists():
        raise ValueError('Refusing existing analysis output')
    frozen, _ = plan(root)
    gate = json.loads((root/'technical_gate.json').read_text())
    if not gate['passed'] or gate['preregistration_sha256'] != digest(root/'preregistration.json'):
        raise ValueError('Technical gate has not passed for these inputs')
    verify_hashes(gate['inputs'])
    rules = frozen['design']
    spec = rules['pilot']
    limit = rules['checks_per_pilot_seed']
    inputs, keyed = {}, {}
    arm_rows, token_rows, temporal_rows, checks = [], [], [], []
    for seed, arm in product(spec['seeds'],rules['arms']):
        path = root/'pilot'/f'{seed}_{arm}'/'metadata.json'
        meta, record, frame = audit_case(path,root,spec['ticks'])
        if ((meta['seed'],meta['arm'],meta['code_commit'],meta['reference_sha256'], meta['schedule_sha256'])
                != (seed,arm,frozen['git_commit'],frozen['reference_sha256'],frozen['schedule_sha256'][str(seed)])):
            raise ValueError('Recorded arm does not match frozen plan')
        inputs[str(path)] = digest(path)
        exposures = len(frame)
        evictions = record['base_evictions']+record['residual_evictions']
        mask_mismatches = int(frame.used.gt(0).ne(frame.b_token.gt(0)).sum())
        aux = {'seed':seed,'arm':arm,'decisions':exposures,'mask_mismatches':mask_mismatches,
               'input_records_fraction': exposures/record['decisions'],
               'base_rows':record['base_mean_occupancy'],'residual_rows':record['residual_mean_occupancy'],
               'base_evictions':record['base_evictions'],'residual_evictions':record['residual_evictions'],
               'evictions_per_1000':1000*evictions/exposures,
               'max_rows':record['max_physical_rows'],'wall_seconds':record['wall_seconds']}
        paired = {}
        for stream, column in [('actual','b_token'),('used','used')]:
            present = frame[column].gt(0)
            positive = frame[present]
            freq = frequencies(frame[column])
            adjacency = temporal(frame,column)
            pairs = frame[['base_id',column]].drop_duplicates()
            x_n = len(frame.base_id.unique())
            aux.update({f'{stream}_presence':float(present.mean()),
                        f'{stream}_positive_n':int(present.sum()),
                        f'{stream}_positive_support':int(np.count_nonzero(freq)),
                        f'{stream}_positive_lag1':lag1(adjacency),
                        f'{stream}_positive_adjacent_n':int(adjacency.sum()),
                        f'{stream}_positive_transition_support':int(np.count_nonzero(adjacency)),
                        f'{stream}_x_token_pairs':len(pairs),
                        f'{stream}_x_token_density':len(pairs)/(11*x_n),
                        f'{stream}_repeat_x_token_fraction':float(frame[['agent_id','base_id',column]].duplicated().mean()),
                        f'{stream}_water_direction_mi_bits':corrected_mi(positive[column],positive.water_direction),
                        f'{stream}_water_here_mi_bits':corrected_mi(positive[column],positive.water_here.gt(0))})
            token_rows.extend({'seed':seed,'arm':arm,'stream':stream,'token':i,
                               'decisions':int(n),'fraction_all':float(n/exposures)}
                for i,n in enumerate(np.r_[int((~present).sum()),freq]))
            temporal_rows.extend({'seed':seed,'arm':arm,'stream':stream,'previous_token':i+1,
                                  'next_token':j+1,'decisions':int(adjacency[i,j])}
                for i,j in product(range(10),repeat=2))
            paired[stream] = freq, adjacency
        true, true_adj = paired['actual']
        used, used_adj = paired['used']
        aux['positive_frequency_tv'] = tv(true,used)
        aux['positive_transition_tv'] = tv(true_adj,used_adj)
        aux['positive_lag1_abs_gap'] = abs(lag1(true_adj)-lag1(used_adj))
        aux['positive_support_missing'] = int(((true >= 20) & (used == 0)).sum())
        arm_rows.append(aux)
        keyed[seed,arm] = meta['initial_matched_sha256'],aux
    for seed in spec['seeds']:
        initial,b = keyed[seed,'B']
        sham_initial,sham = keyed[seed,'B-sham']
        if initial != sham_initial:
            raise ValueError('Initial physical state or RNG mismatch')
        true_mi = sham['actual_water_direction_mi_bits']
        used_mi = sham['used_water_direction_mi_bits']
        base_gap = abs(sham['base_rows']/b['base_rows'] - 1)
        residual_gap = abs(sham['residual_rows']/b['residual_rows'] - 1)
        eviction_gap = abs(sham['evictions_per_1000']-b['evictions_per_1000'])
        flags = {
            'mask': sham['mask_mismatches'] == limit['mask_mismatches'],
            'coverage': sham['input_records_fraction'] == limit['input_records_fraction'],
            'support': sham['positive_support_missing'] == 0,
            'frequency': sham['positive_frequency_tv'] <= limit['max_positive_frequency_tv'],
            'lag1': sham['positive_lag1_abs_gap'] <= limit['max_positive_lag1_agreement_gap'],
            'joint_transition': sham['positive_transition_tv'] <= limit['max_positive_joint_transition_tv'],
            'occupancy': max(base_gap,residual_gap) <= limit['max_base_and_residual_occupancy_relative_gap'],
            'eviction': eviction_gap <= limit['max_eviction_rate_gap_per_1000'],
            'context_exposure': sham['actual_positive_n'] >= 5000,
            'detectable_true_context': true_mi >= .004,
            'context_attenuation': used_mi <= .5*true_mi and true_mi > 0,
        }
        checks.append({'seed':seed,**flags,'base_occupancy_relative_gap':base_gap,
            'residual_occupancy_relative_gap':residual_gap,'eviction_rate_gap_per_1000':eviction_gap,
            'between_arm_presence_gap':sham['used_presence']-b['used_presence'],
            'used_over_true_direction_mi':used_mi/true_mi if true_mi else np.nan,
            'qualified':all(flags.values())})
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('diagnostics',arm_rows),('token_counts',token_rows),
                       ('positive_transitions',temporal_rows),('checks',checks)]:
        save_csv(output/(name+'.csv'),pd.DataFrame(rows))
    save_json(output/'verification.json', {'technical_gate_passed':True,
        'both_seeds_qualified':all(c['qualified'] for c in checks),
        'cases':len(arm_rows),'checks':[{'seed':c['seed'],'qualified':c['qualified'],
                    'failed':[k for k,v in c.items() if type(v) is bool and not v and k != 'qualified']}
                   for c in checks],
        'primary_runs':0,'preregistration_sha256':digest(root/'preregistration.json'),
        'technical_gate_sha256':digest(root/'technical_gate.json'),'case_hashes':inputs,
        'outputs':{str(p):digest(p) for p in sorted(output.glob('*.csv'))}})
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    analyze(**vars(parser.parse_args()))
