"""Matched-seed ecological and learning diagnostics for the fixed v084 study."""
from itertools import product
from pathlib import Path
from time import perf_counter, process_time
import argparse
import json

import numpy as np
import pandas as pd

from experiments.analyze_resource_ecology import founder_survival, summary
from experiments.dynamic_resource_metrics import origin_integrity
from experiments.future_resource_io import digest, save_csv, save_json
from experiments.state_generalization_study import (ARCHITECTURES, ROOT, OUTPUT, case_path,
    gate, plan, read_case, schedule_for, peak)

OUTCOMES = ('water_per_decision', 'equal_agent_water', 'founder_rmst', 'water_per_attempt',
            'population', 'births', 'deaths', 'dehydration_deaths', 'starvation_deaths',
            'updated_prediction_rate', 'exact_reuse_rate', 'first_full_rate')


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def inspect_case(path, root, ticks_expected):
    meta, files = read_case(path)
    ticks = pd.read_csv(files['ticks'])
    life = pd.read_csv(files['individuals'])
    hist = pd.read_csv(files['histograms'])
    probes = pd.read_csv(files['probes'])
    actual = pd.read_csv(files['decisions'], float_precision='round_trip')
    stats = meta['statistics']
    cfg = meta['config']
    schedule = schedule_for(meta['seed'], meta['ecology'])
    if meta['preregistration_sha256'] != digest(root / 'preregistration.json'):
        raise ValueError('Recording differs from preregistration')
    if meta['schedule_sha256'] != schedule.checksum() or ticks.schedule_epoch.tolist() != [schedule.epoch(t) for t in ticks.tick]:
        raise ValueError('Exogenous schedule or epoch mismatch')
    if meta['social_mode'] != {'A': 'none', 'B': 'perception', 'C': 'memory'}[meta['mode']]:
        raise ValueError('Incorrect social mode')
    if cfg['learning_memory_capacity'] != 256 or cfg['vocal_learning_memory_capacity'] != 256:
        raise ValueError('Q capacity changed')
    if meta['tick'] != ticks_expected and stats['population'] != 0:
        raise ValueError('Living case has incomplete follow-up')
    if ticks.tick.tolist() != list(range(meta['tick'] + 1)) or ticks.max_physical_rows.max() > 256:
        raise ValueError('Tick coverage or capacity failed')
    if (ticks.full_rows + ticks.base_rows + ticks.residual_rows > ticks.population * ticks.max_physical_rows).any():
        raise ValueError('Inconsistent component occupancy')
    if (meta['architecture'] == 'Q1' and ticks.full_rows.any() or
        meta['architecture'] == 'Q0' and (ticks.base_rows + ticks.residual_rows).any() or
        meta['mode'] == 'A' and ticks.residual_rows.any()):
        raise ValueError('Unexpected retained components')
    origin_integrity(actual, cfg['world_width'], cfg['world_height'])
    if not actual.tick.between(1, meta['tick']).all() or not np.isfinite(actual.reward).all():
        raise ValueError('Decision timing/reward invalid')
    if len(life) != cfg['initial_population'] + stats['births'] or life.agent_id.duplicated().any():
        raise ValueError('Incomplete individual records')
    if life.founder.sum() != 100 or life.censored.sum() != stats['population'] or life.censored.eq(0).sum() != stats['deaths']:
        raise ValueError('Founder/survival/population accounting failed')
    last = actual.groupby('agent_id').terminal.agg(['sum', 'last']).reindex(life.agent_id).fillna(0)
    if not np.array_equal(last['sum'], 1 - life.censored) or not np.array_equal(last['last'], 1 - life.censored):
        raise ValueError('Terminal flags disagree with recorded death/censoring')
    for resource in ('food', 'water'):
        consumed = int(actual[resource + '_consumed'].sum())
        if consumed != stats[resource + '_consumed'] or consumed != int(life[resource].sum()):
            raise ValueError('Actual consumption totals mismatch')
        expected = cfg['initial_' + resource] + ticks[resource + '_regenerated'] - ticks[resource + '_consumed']
        if not expected.equals(ticks[resource + '_stock']) or ticks[resource + '_rejected'].any():
            raise ValueError('Supply/capacity accounting mismatch')
        if not ticks[resource + '_realized'].cumsum().equals(ticks[resource + '_regenerated']):
            raise ValueError('Actual regeneration mismatch')
    n = len(actual)
    if n != len(actual.sequence) or n != life.opportunities.sum() or n != ticks.decisions.sum():
        raise ValueError('Decision exposures differ')
    if ticks.updates.sum() != stats['total_learning_updates'] or n - int(life.censored[life.opportunities.gt(0)].sum()) != ticks.updates.sum():
        raise ValueError('Missing TD or fabricated end update')
    if ticks.terminal_updates.sum() != stats['deaths']:
        raise ValueError('Terminal learning count mismatch')
    for metric, count in {'td_error': ticks.updates.sum(), 'reward': n, 'vocal_choice': n,
                          'life_unique_x': len(life), 'life_unique_full': len(life)}.items():
        if hist.loc[hist.metric.eq(metric), 'count'].sum() != count:
            raise ValueError('Diagnostic histogram coverage mismatch: ' + metric)
    if ticks.signals.sum() != stats['signals_emitted'] or ticks[['identified', 'masked', 'silence']].sum().sum() != n:
        raise ValueError('Vocal/receive count mismatch')
    attempts = int(actual.action.eq(5).sum())
    if attempts != int(life.drink_attempts.sum()):
        raise ValueError('Actual drink attempts differ from life records')
    actors = life[life.opportunities.gt(0)]
    water = stats['water_consumed']
    q1 = meta['architecture'] == 'Q1'
    residual = q1 and meta['mode'] != 'A'
    tot = ticks.sum(numeric_only=True)
    result = {**{k: meta[k] for k in ('ecology', 'architecture', 'mode', 'seed', 'tick')},
        **{k: stats[k] for k in ('population','births','deaths','dehydration_deaths','starvation_deaths','energy_deaths')},
        **founder_survival(life, ticks_expected), 'decisions': n, 'actor_n': len(actors),
        'water': water, 'drink_attempts': attempts, 'failed_drinking': attempts - water,
        'water_per_decision': ratio(water, n), 'water_per_attempt': ratio(water, attempts),
        'equal_agent_water': (actors.water / actors.opportunities).mean(),
        'unique_x': int(tot.first_x), 'unique_full': int(tot.first_full),
        'first_x_rate': ratio(tot.first_x, n), 'first_full_rate': ratio(tot.first_full, n),
        'full_mean_visits': ratio(n, tot.first_full),
        'exact_reuse_rate': ratio(tot.exact_full_reuse, n),
        'updated_prediction_rate': ratio(tot.updated_prediction, n),
        'base_reuse_rate': ratio(tot.base_reuse, n) if q1 else np.nan,
        'residual_reuse_rate': ratio(tot.residual_reuse, n) if residual else np.nan,
        'cross_suffix_rate': ratio(tot.cross_suffix_reuse, n) if residual else np.nan,
        'first_full_transfer_rate': ratio(tot.first_full_transfer, tot.first_full) if residual else np.nan,
        'first_full_transfer_count': int(tot.first_full_transfer) if residual else np.nan,
        'nonzero_residual_rate': ratio(tot.nonzero_residual, n) if residual else np.nan,
        'mean_residual_linf': ratio(tot.residual_linf_sum, n) if residual else np.nan,
        'greedy_change_rate': ratio(tot.greedy_set_changed, n) if residual else np.nan,
        'outside_base_greedy_rate': ratio(tot.chosen_outside_base_greedy, n) if residual else np.nan,
        'exploit_outside_base_rate': ratio(tot.exploit_outside_base_greedy, n - tot.exploratory) if residual else np.nan,
        'residual_policy_tv': ratio(tot.residual_policy_tv_sum, n) if residual else np.nan,
        'exploration_rate': ratio(tot.exploratory, n), 'physical_updates': int(tot.updates),
        'mean_abs_td': ratio(tot.td_abs_sum, tot.updates), 'mean_abs_q_change': ratio(tot.q_change_abs_sum, tot.updates),
        'signals_rate': ratio(tot.signals, n), 'identified_rate': ratio(tot.identified, n), 'masked_rate': ratio(tot.masked, n),
        'final_vocal_rows': ratio(ticks.vocal_rows.iloc[-1], stats['population']),
        'water_regenerated': stats['water_regenerated'], 'food_regenerated': stats['food_regenerated'],
        'max_physical_rows': int(ticks.max_physical_rows.max()),
        'peak_bytes': meta['runtime']['peak_bytes'], 'wall_seconds': meta['runtime']['wall_seconds'],
        'cpu_seconds': meta['runtime']['cpu_seconds'], 'recorded_bytes': sum(f['bytes'] for f in meta['files'].values())}
    for component in ('full', 'base', 'residual'):
        rows = tot[component + '_rows']
        result[component + '_mean_occupancy'] = ratio(rows, tot.population)
        result[component + '_mean_retained_updates'] = ratio(tot[component + '_retained_updates'], rows)
        result[component + '_evictions'] = int(tot[component + '_evictions'])
        result[component + '_allocations'] = int(tot[component + '_allocations'])
    result['total_mean_occupancy'] = sum(result[c + '_mean_occupancy'] for c in ('full','base','residual'))
    for index in range(8):
        result[f'action_{index}_rate'] = ratio(tot[f'action_{index}'], n)
    return result, ticks, life, hist, probes


def contrasts(frame, metrics=OUTCOMES):
    expressions = {
        **{f'Q1-Q0/{m}': [(1, 'Q1', m), (-1, 'Q0', m)] for m in 'ABC'},
        **{f'B-A/{q}': [(1, q, 'B'), (-1, q, 'A')] for q in ARCHITECTURES},
        **{f'C-B/{q}': [(1, q, 'C'), (-1, q, 'B')] for q in ARCHITECTURES},
        'perception_interaction': [(1,'Q1','B'),(-1,'Q1','A'),(-1,'Q0','B'),(1,'Q0','A')],
        'memory_interaction': [(1,'Q1','C'),(-1,'Q1','B'),(-1,'Q0','C'),(1,'Q0','B')],
    }
    index = frame.set_index(['ecology','seed','architecture','mode'], verify_integrity=True)
    rows = []
    for ecology, seed in product(sorted(frame.ecology.unique()), sorted(frame.seed.unique())):
        for contrast, terms in expressions.items():
            for metric in metrics:
                row = {'ecology': ecology, 'seed': seed, 'contrast': contrast, 'metric': metric}
                parts = []
                for i, (sign, q, mode) in enumerate(terms, 1):
                    key = (ecology, seed, q, mode)
                    source = index.loc[key] if key in index.index else {}
                    value = source.get(metric, np.nan)
                    parts.append(sign * value)
                    row.update({f'term{i}': q + '/' + mode, f'value{i}': value, f'sign{i}': sign,
                                f'decisions{i}': source.get('decisions'), f'water{i}': source.get('water'),
                                f'founders{i}': source.get('founder_n'), f'actors{i}': source.get('actor_n'),
                                f'attempts{i}': source.get('drink_attempts')})
                row['difference'] = sum(parts)
                row['missing'] = bool(pd.isna(row['difference']))
                rows.append(row)
    return pd.DataFrame(rows)


def review_or_analyze(root, output, phase):
    start, cpu = perf_counter(), process_time()
    frozen = plan(root)
    spec = frozen['design'][phase]
    gate(root, {'calibration': 'validation', 'pilot': 'calibration_review', 'primary': 'pilot_review'}[phase])
    output = output / phase
    if output.exists():
        raise ValueError('Refusing existing analysis output')
    runs, time_series, life_rows, hist_rows, probe_rows = [], [], [], [], []
    inputs = {}
    initial = {}
    match_a = {}
    for ecology, architecture, mode, seed in product(frozen['design']['ecologies'], ARCHITECTURES, spec['modes'], spec['seeds']):
        path = case_path(root, phase, ecology, architecture, mode, seed)
        meta = json.loads(path.read_text())
        if (meta['ecology'], meta['architecture'], meta['mode'], meta['seed'], meta['phase']) != (ecology, architecture, mode, seed, phase):
            raise ValueError('Wrong case identity')
        record, ticks, life, hist, probes = inspect_case(path, root, spec['ticks'])
        tag = {'ecology': ecology, 'architecture': architecture, 'mode': mode, 'seed': seed}
        matched = (meta['initial_agents_rng_sha256'], meta['fingerprints']['initial_ecology'], meta['schedule_sha256'])
        if initial.setdefault((ecology, seed), matched) != matched:
            raise ValueError('Initial world, bodies or RNG not matched')
        cfg_gate = frozen['design']['gates']
        best = (record['tick'] == spec['ticks'] and record['population'] > 0 and
                record['decisions'] >= cfg_gate['minimum_decisions'] and
                record['wall_seconds'] <= cfg_gate['max_seconds'] and record['peak_bytes'] <= cfg_gate['max_rss_bytes'])
        record['technical_gate'] = best
        if phase == 'calibration':
            # Both A learners have the same numerical update and row policy.
            reference = match_a.setdefault((ecology, seed), (meta['action_sha256'], meta['statistics']))
            if reference != (meta['action_sha256'], meta['statistics']):
                raise ValueError('A-mode architecture control diverged')
        inputs[str(path)] = digest(path)
        runs.append(record)
        time_series.append(ticks.assign(**tag))
        life_rows.append(life.assign(**tag))
        hist_rows.append(hist.assign(**tag))
        if not probes.empty:
            probe_rows.append(probes.assign(**tag))
        print('Checked', phase, ecology, architecture, mode, seed, record['decisions'], flush=True)
    frame = pd.DataFrame(runs)
    tables = {'runs': frame, 'timeseries': pd.concat(time_series), 'individuals': pd.concat(life_rows),
              'histograms': pd.concat(hist_rows)}
    if probe_rows:
        probes = pd.concat(probe_rows)
        probes['policy_tv'] = probes.policy_tv_sum / probes.pairs.replace(0, np.nan)
        probes['ranking_changed_fraction'] = probes.ranking_changes / probes.pairs.replace(0, np.nan)
        tables['probes'] = probes
    if phase == 'primary':
        tables['seed_summary'] = summary(frame, ['ecology','architecture','mode'], [c for c in frame.select_dtypes('number') if c != 'seed'])
        paired = contrasts(frame)
        tables['paired_by_seed'] = paired
        tables['paired_summary'] = paired.groupby(['ecology','contrast','metric']).difference.agg(
            mean='mean', std='std', min='min', max='max', n='count',
            positive=lambda s: int((s > 0).sum()), negative=lambda s: int((s < 0).sum()),
            zero=lambda s: int((s == 0).sum()), missing=lambda s: int(s.isna().sum())).reset_index()
    for name, table in tables.items():
        save_csv(output / (name + '.csv'), table)
    passed = bool(frame.technical_gate.all()) if phase != 'primary' else True
    receipt = {'passed': passed, 'phase': phase, 'cases': len(frame), 'inputs': inputs,
        'preregistration_sha256': digest(root / 'preregistration.json'),
        'outputs': {str(output / (k + '.csv')): digest(output / (k + '.csv')) for k in tables},
        'wall_seconds': perf_counter() - start, 'cpu_seconds': process_time() - cpu, 'peak_bytes': peak()}
    save_json(output / 'receipt.json', receipt)
    if phase != 'primary':
        receipt['inputs'][str(output / 'receipt.json')] = digest(output / 'receipt.json')
        save_json(root / (phase + '_review.json'), receipt)
    print(phase, 'cases', len(frame), 'passed', passed, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--phase', choices=('calibration','pilot','primary'), required=True)
    review_or_analyze(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
