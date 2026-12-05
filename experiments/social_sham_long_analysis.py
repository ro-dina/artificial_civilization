"""Audit windowed representation and capacity match, without ranking ecological outcomes."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.future_resource_io import digest, save_csv, save_json, verify_hashes
from experiments.social_sham_analysis import audit_case, corrected_mi, frequencies, temporal, tv
from experiments.social_sham_long_study import ROOT, plan, read
from experiments.social_sham_pressure import COMPONENTS, PRESSURE_FIELDS, STAGES

OUTPUT = Path('analysis/social_sham_long_v086')
PASS, FAIL, UNKNOWN = 'pass', 'fail', 'indeterminate'
CAP = 256


def read_pressure(folder, meta, frame):
    path = folder/'pressure.csv.gz'
    verify_hashes({str(path): meta['pressure_sha256']})
    pressure = pd.read_csv(path)
    if (tuple(pressure.columns) != PRESSURE_FIELDS or not pressure.sequence.equals(frame.sequence)
            or pressure.sequence.tolist() != list(range(len(frame)))
            or not all(pd.api.types.is_integer_dtype(t) for t in pressure.dtypes)
            or (pressure < 0).any().any()):
        raise ValueError('Pressure fields invalid or missing decision coverage')
    joined = pd.concat((frame, pressure.drop(columns='sequence')), axis=1)
    if joined.duplicated(['agent_id', 'own_index']).any():
        raise ValueError('Duplicate own decision index')
    for stage in STAGES:
        joined[f'{stage}_rows'] = sum(joined[f'{stage}_{c}_rows'] for c in COMPONENTS)
        if joined[f'{stage}_rows'].gt(CAP).any():
            raise ValueError('Decision residency exceeds capacity')
    for kind in ('allocations', 'opportunities', 'evictions'):
        joined[kind] = sum(joined[f'{c}_{kind}'] for c in COMPONENTS)
    if not joined.opportunities.equals(joined.evictions):
        raise ValueError('Full-table allocation / eviction counts differ')
    for c in COMPONENTS:
        expected = joined[f'pre_{c}_rows'] + joined[f'{c}_allocations'] - joined[f'{c}_evictions']
        if (not expected.equals(joined[f'end_{c}_rows'])
                or joined[f'{c}_opportunities'].gt(joined[f'{c}_allocations']).any()):
            raise ValueError('Component capacity balance mismatch')
    ticks = pd.read_csv(folder/'ticks.csv.gz')
    tally = [f'{c}_{kind}' for c, kind in product(COMPONENTS, ('allocations', 'evictions'))]
    by_tick = joined.groupby('tick')[tally].sum().reindex(ticks.tick, fill_value=0)
    if not np.array_equal(by_tick.to_numpy(), ticks[tally].to_numpy()):
        raise ValueError('Per-decision pressure differs from per-tick counters')
    # Check residency continuity within each actor, independent of the snapshot writer.
    joined = joined.sort_values(['agent_id', 'own_index'])
    own = joined.groupby('agent_id', sort=False)
    for c in COMPONENTS:
        if not joined[f'pre_{c}_rows'].eq(own[f'end_{c}_rows'].shift().fillna(0)).all():
            raise ValueError('Unexplained row residency between successive decisions')
    return ticks, joined


def repeat_exposure(frame):
    frame = frame.copy()
    for stream, col in (('actual', 'b_token'), ('used', 'used')):
        frame[f'{stream}_revisit'] = frame.duplicated(['agent_id', 'base_id', col])
    return frame


def lag_counts(frame, col, lags):
    """Matching endpoint counts inside consecutive positive segments of each actor."""
    own = frame.groupby('agent_id', sort=False)
    step = frame.own_index.eq(own.own_index.shift() + 1) & frame[col].gt(0) & own[col].shift().gt(0)
    segments = (~step).cumsum()
    groups = frame[col].groupby(segments, sort=False)
    output = {}
    for lag in lags:
        previous = groups.shift(lag)
        output[lag] = int(previous.notna().sum()), int(previous.eq(frame[col]).sum())
    return output


def fraction(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def representation(frame, col, stream, lags):
    positive = frame[frame[col].gt(0)]
    frequencies_positive, transitions = frequencies(frame[col]), temporal(frame, col)
    n = len(frame)
    visits = lag_counts(frame, col, lags)
    x_n = frame.base_id.nunique()
    pairs = len(frame[['base_id', col]].drop_duplicates())
    result = {
        f'{stream}_positive_n': len(positive), f'{stream}_presence': fraction(len(positive), n),
        f'{stream}_positive_support': int(np.count_nonzero(frequencies_positive)),
        f'{stream}_positive_transition_support': int(np.count_nonzero(transitions)),
        f'{stream}_x_token_pairs': pairs, f'{stream}_x_token_density': fraction(pairs, 11 * x_n),
        f'{stream}_positive_x_token_pairs': len(positive[['base_id', col]].drop_duplicates()),
        f'{stream}_positive_revisit_fraction': positive[f'{stream}_revisit'].mean(),
        f'{stream}_water_direction_mi_bits': corrected_mi(positive[col], positive.water_direction),
        f'{stream}_water_here_mi_bits': corrected_mi(positive[col], positive.water_here.gt(0)),
    }
    for lag, (exposures, matches) in visits.items():
        result[f'{stream}_lag{lag}_n'] = exposures
        result[f'{stream}_lag{lag}_agreement'] = fraction(matches, exposures)
    return result, frequencies_positive, transitions


def window_metrics(frame, ticks, thresholds, donor):
    decisions = len(frame)
    actor_ticks = int(ticks.population.sum())
    result = {
        'decisions': decisions, 'actors': frame.agent_id.nunique(), 'living_agent_ticks': actor_ticks,
        'physical_updates': int(ticks.updates.sum()), 'terminal_updates': int(ticks.terminal_updates.sum()),
        'mask_mismatches': int(frame.b_token.gt(0).ne(frame.used.gt(0)).sum()),
        'exposure_mismatches': decisions - int(ticks.decisions.sum()), 'distinct_x': frame.base_id.nunique(),
        'agents_with_eviction': frame.loc[frame.opportunities.gt(0), 'agent_id'].nunique(),
    }
    for stage in STAGES:
        at_cap = int(frame[f'{stage}_rows'].eq(CAP).sum())
        result[f'{stage}_at_cap_n'] = at_cap
        result[f'{stage}_at_cap_fraction'] = fraction(at_cap, decisions)
        for c in COMPONENTS:
            result[f'{stage}_{c}_mean_rows'] = frame[f'{stage}_{c}_rows'].mean()
    for component in COMPONENTS:
        result[f'{component}_retained_mean_rows'] = fraction(ticks[f'{component}_rows'].sum(), actor_ticks)
    for prefix in ('', 'base_', 'residual_'):
        for kind in ('allocations', 'opportunities', 'evictions'):
            key = prefix + kind
            result[key] = int(frame[key].sum())
            result[f'{key}_per_1000_decisions'] = fraction(1000 * result[key], decisions)
        result[f'{prefix}full_allocation_fraction'] = fraction(result[prefix+'opportunities'],
                                                               result[prefix+'allocations'])
    result['base_victim_fraction'] = fraction(result['base_evictions'], result['evictions'])
    a, freq, joint = representation(frame, 'b_token', 'actual', thresholds['lags'])
    u, used_freq, used_joint = representation(frame, 'used', 'used', thresholds['lags'])
    result.update(a)
    result.update(u)
    common = thresholds['common_support_n']
    # Donor margins include episode starts. The joint distribution is conditional on two positive turns.
    result.update({
        'positive_frequency_tv': tv(freq, used_freq),
        'positive_transition_tv': tv(joint, used_joint),
        'donor_frequency_tv': tv(donor.sum(axis=0), freq),
        'donor_transition_tv': tv(donor[1:], joint),
        'missing_common_tokens': int(((freq >= common) & (used_freq == 0)).sum()),
        'missing_common_transitions': int(((joint >= common) & (used_joint == 0)).sum()),
        'positive_revisit_abs_gap': abs(a['actual_positive_revisit_fraction'] - u['used_positive_revisit_fraction']),
    })
    for lag in thresholds['lags']:
        result[f'lag{lag}_abs_gap'] = abs(a[f'actual_lag{lag}_agreement'] - u[f'used_lag{lag}_agreement'])
    return result, (freq, joint, used_freq, used_joint)


def check(ok):
    return PASS if ok else FAIL


def upper(value, maximum, adequate=True):
    return check(value <= maximum) if adequate and np.isfinite(value) else UNKNOWN


def combine(statuses):
    statuses = set(statuses)
    return FAIL if FAIL in statuses else UNKNOWN if UNKNOWN in statuses else PASS


def compare(b, sham, t):
    positive = sham['actual_positive_n'] >= t['positive_n']
    true_mi = sham['actual_water_direction_mi_bits']
    used_ratio = fraction(sham['used_water_direction_mi_bits'], true_mi)
    flags = {
        'mask': check(sham['mask_mismatches'] == 0),
        'coverage': check(b['exposure_mismatches'] == sham['exposure_mismatches'] == 0),
        'token_support': check(sham['missing_common_tokens'] == 0) if positive else UNKNOWN,
        'transition_support': check(sham['missing_common_transitions'] == 0) if positive else UNKNOWN,
        'frequency': upper(sham['positive_frequency_tv'], t['frequency_tv'], positive),
        'joint_transition': upper(sham['positive_transition_tv'], t['transition_tv'], positive),
        'positive_revisit': upper(sham['positive_revisit_abs_gap'], t['revisit_abs_gap'], positive),
        'water_direction_attenuation': upper(used_ratio, t['max_used_fraction_of_water_direction_bits'],
                                             positive and true_mi >= t['min_water_direction_bits']),
    }
    measured = {'used_over_actual_direction_mi': used_ratio,
                'between_arm_presence_gap': sham['used_presence'] - b['used_presence']}
    for lag in t['lags']:
        flags[f'lag{lag}'] = upper(sham[f'lag{lag}_abs_gap'], t['lag_agreement_abs_gap'],
                                  min(sham[f'actual_lag{lag}_n'], sham[f'used_lag{lag}_n']) >= t['lag_n'])
    for arm, row in (('b', b), ('sham', sham)):
        for metric, limit in (('frequency', 'frequency_tv'), ('transition', 'transition_tv')):
            flags[f'{arm}_donor_{metric}'] = upper(row[f'donor_{metric}_tv'], t[limit],
                                                    row['actual_positive_n'] >= t['positive_n'])
    distribution = combine(flags.values())
    occupancy = []
    for c in COMPONENTS:
        field = c + '_retained_mean_rows'
        v = abs(fraction(sham[field], b[field]) - 1)
        measured[c + '_occupancy_relative_gap'] = v
        flags[c + '_occupancy'] = upper(v, t['occupancy_relative_gap'])
        occupancy.append(flags[c + '_occupancy'])
    qualified_exposure = all(
        row['choice_at_cap_n'] >= t['min_at_cap_choice_decisions_per_arm']
        and row['opportunities'] >= t['min_eviction_opportunities_per_arm']
        and row['agents_with_eviction'] >= t['min_agents_with_eviction_per_arm']
        for row in (b, sham)
    )
    capacity = []
    for metric, limit in (
        ('choice_at_cap_fraction', 'at_cap_choice_abs_gap'),
        ('full_allocation_fraction', 'full_allocation_fraction_abs_gap'),
        ('evictions_per_1000_decisions', 'eviction_gap_per_1000'),
        ('base_evictions_per_1000_decisions', 'eviction_gap_per_1000'),
        ('residual_evictions_per_1000_decisions', 'eviction_gap_per_1000'),
        ('base_victim_fraction', 'base_victim_fraction_abs_gap'),
    ):
        gap = abs(sham[metric] - b[metric])
        measured[metric + '_abs_gap'] = gap
        flags[metric + '_match'] = upper(gap, t[limit], qualified_exposure)
        capacity.append(flags[metric + '_match'])
    return {**measured, **flags, 'distribution_status': distribution, 'occupancy_status': combine(occupancy),
            'capacity_adequate': qualified_exposure, 'capacity_status': combine(capacity)}


def analyze(root, output):
    if output.exists():
        raise ValueError('Refusing to overwrite existing analysis directory')
    frozen, reference = plan(root)
    technical = read(root/'technical_gate.json')
    if not technical['passed'] or technical['preregistration_sha256'] != digest(root/'preregistration.json'):
        raise ValueError('Technical gate missing')
    verify_hashes(technical['inputs'])
    spec = frozen['design']
    threshold = spec['thresholds']
    windows = tuple(zip(spec['window_edges'], spec['window_edges'][1:]))
    donor = np.asarray(reference.counts)
    metrics, tokens, joint, checks, seeds, inputs = [], [], [], [], [], {}
    for seed in spec['seeds']:
        arms, initials = {}, set()
        for arm in spec['arms']:
            path = root/'validity'/f'{seed}_{arm}'/'metadata.json'
            meta, _, frame = audit_case(path, root, spec['ticks'])
            if ((meta['seed'], meta['arm'], meta['code_commit'], meta['reference_sha256'], meta['observation_enabled'])
                    != (seed, arm, frozen['git_commit'], frozen['reference_sha256'], True)):
                raise ValueError('Validation recording differs from preregistration')
            inputs[str(path)] = digest(path)
            initials.add(meta['initial_matched_sha256'])
            ticks, frame = read_pressure(path.parent, meta, frame)
            frame = repeat_exposure(frame)
            arms[arm] = {}
            for start, end in windows:
                key = {'seed': seed, 'start_exclusive': start, 'end_inclusive': end, 'arm': arm}
                scoped = frame[frame.tick.gt(start) & frame.tick.le(end)]
                tick_scope = ticks[ticks.tick.gt(start) & ticks.tick.le(end)]
                row, counts = window_metrics(scoped, tick_scope, threshold, donor)
                arms[arm][start, end] = row
                metrics.append({**key, **row})
                for stream, freq, transitions in (('actual', *counts[:2]), ('used', *counts[2:])):
                    tokens.extend({**key, 'stream': stream, 'token': i + 1, 'n': int(n)}
                                  for i, n in enumerate(freq))
                    joint.extend({**key, 'stream': stream, 'from': i+1, 'to': j+1, 'n': int(transitions[i, j])}
                                 for i, j in product(range(10), repeat=2))
        if len(initials) != 1:
            raise ValueError('Initial paired environment and common RNG differ')
        rows = []
        for start, end in windows:
            rows.append({'seed': seed, 'start_exclusive': start, 'end_inclusive': end,
                         **compare(arms['B'][start, end], arms['B-sham'][start, end], threshold)})
        checks.extend(rows)
        late_enough = any(r['capacity_adequate'] and r['start_exclusive'] >= spec['late_window_start_at_least']
                          for r in rows)
        measured_caps = [r['capacity_status'] for r in rows if r['capacity_adequate']]
        capacity = combine([*measured_caps, PASS if late_enough else UNKNOWN])
        distribution = combine(r['distribution_status'] for r in rows)
        occupancy = combine(r['occupancy_status'] for r in rows)
        seeds.append({'seed': seed, 'distribution': distribution, 'occupancy': occupancy, 'capacity': capacity,
                      'capacity_windows_adequate': sum(r['capacity_adequate'] for r in rows),
                      'any_adequate_late_window': late_enough, 'status': combine([distribution, occupancy, capacity])})
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [('window_metrics', metrics), ('window_checks', checks), ('seed_checks', seeds),
                       ('positive_token_counts', tokens), ('positive_transition_counts', joint)]:
        save_csv(output/f'{name}.csv', pd.DataFrame(rows))
    save_json(output/'verification.json', {
        'status': combine(s['status'] for s in seeds), 'seed_checks': seeds, 'cases': len(inputs),
        'case_metadata': inputs, 'primary_runs': 0,
        'preregistration_sha256': digest(root/'preregistration.json'),
        'technical_gate_sha256': digest(root/'technical_gate.json'),
        'outputs': {str(p): digest(p) for p in sorted(output.glob('*.csv'))}
    })
    print(pd.DataFrame(seeds).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    analyze(**vars(parser.parse_args()))
