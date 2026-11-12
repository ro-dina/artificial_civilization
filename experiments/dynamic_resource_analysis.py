"""v083 actual acquisition/survival and frozen transition windows; no predictors."""
from pathlib import Path
from time import perf_counter, process_time
import argparse
import json

import numpy as np
import pandas as pd

from simulation.dense_resources import read_dense
from simulation.controls_observer import C_PAIRS
from simulation.dynamic_resource_observer import ZONES
from experiments.dynamic_resource_study import ROOT, OUTPUT, plan, case_path, load, schedule_for, check_receipt, peak
from experiments.dynamic_resource_metrics import (origin_integrity, patch_distances, acquisition_intervals,
    transition_windows, adaptation_latency, paired_effects, effect_summary, founder_survival, gini, summary)
from experiments.future_resource_io import digest, save_json, save_csv

ORIGIN_COLUMNS = ['sequence', 'tick', 'agent_id', 'own_index', 'birth_tick', 'generation', 'age', 'base_id',
    'x', 'y', 'post_x', 'post_y', 'action', 'exploratory', 'b_token', 'c_token',
    'water_here', 'water_consumed', 'food_consumed', 'visible_individuals', 'terminal']
PAIRED_METRICS = ['water_per_decision', 'mean_individual_water_rate', 'water_success_per_attempt', 'founder_rmst',
    'population', 'births', 'deaths', 'dehydration_deaths', 'starvation_deaths', 'energy_deaths',
    'water_rate_gini', 'water_per_moved_step', 'mean_steps_before_water', 'mean_own_decisions_before_water',
    'water_rich_fraction', 'current_patch_fraction', 'mean_current_distance', 'mean_former_distance',
    'current_toward_per_moved', 'former_toward_per_moved', 'mean_visible_individuals',
    'failed_drinking_per_decision', 'first_state_fraction', 'q_mean_state_visits', 'q_mean_occupancy',
    'q_evictions_per_decision', 'emission_rate', 'identified_fraction', 'masked_fraction',
    'food_realized', 'water_realized']


def dense_audit(path, meta, files):
    ticks = pd.read_csv(files['ticks'])
    if ticks.tick.tolist() != list(range(meta['tick'] + 1)):
        raise ValueError('Incomplete finalized statistics')
    binary = path.parent / meta['dense']['file']
    counts = 0
    for tick, food, water in read_dense(binary):
        for r, values in (('food', food), ('water', water)):
            expected = meta['config']['simulation']['initial_' + r] + ticks.loc[tick, r + '_regenerated'] - ticks.loc[tick, r + '_consumed']
            if sum(values) != expected:
                raise ValueError('Independent dense readback mass balance failed')
        counts += 1
    if counts != meta['tick'] + 1:
        raise ValueError('Missing dense tick')
    return ticks, counts


def integrity(path, meta, files):
    ticks, frames = dense_audit(path, meta, files)
    life = pd.read_csv(files['individuals'])
    if life.agent_id.duplicated().any() or len(life) != 100 + meta['statistics']['births']:
        raise ValueError('Missing/duplicate individual life record')
    if int(life.founder.sum()) != 100 or int(life.censored.eq(0).sum()) != meta['statistics']['deaths']:
        raise ValueError('Founder/death accounting mismatch')
    if int(life.opportunities.sum()) != meta['totals']['decisions']:
        raise ValueError('Individual exposure accounting mismatch')
    rt = pd.read_csv(files['resource_ticks']); dt = pd.read_csv(files['dynamic_ticks'])
    if rt.tick.tolist() != ticks.tick.tolist() or dt.tick.tolist() != ticks.tick.tolist():
        raise ValueError('Incomplete ecology diagnostics')
    schedule = schedule_for(meta['seed'], meta['condition'])
    if meta['schedule_sha256'] != schedule.checksum():
        raise ValueError('Schedule identity mismatch')
    for row in dt.itertuples(index=False):
        if row.epoch != schedule.epoch(row.tick) or bool(row.transition) != (row.tick in schedule.ticks[1:]):
            raise ValueError('Schedule epoch/transition timing mismatch')
        expected = schedule.centers[row.epoch]
        if json.loads(row.centers_json) != [list(c) for c in expected]:
            raise ValueError('Current patch labels mismatch')
        if row.epoch:
            if json.loads(row.former_centers_json) != [list(c) for c in schedule.centers[row.epoch - 1]]:
                raise ValueError('Former patch labels mismatch')
        elif pd.notna(row.former_centers_json):
            raise ValueError('Former patches invented before first transition')
    if int(dt.decisions.sum()) != meta['totals']['decisions']:
        raise ValueError('Per-tick decision accounting mismatch')
    for r in ('food', 'water'):
        if int(life[r].sum()) != meta['statistics'][r + '_consumed']:
            raise ValueError('Life/aggregate acquisition mismatch')
        if not np.array_equal(dt[[r + '_stock_' + z for z in ZONES]].sum(axis=1), rt[r + '_stock']):
            raise ValueError('Zone stock accounting mismatch')
        if not np.array_equal(dt[[r + '_supply_' + z for z in ZONES]].sum(axis=1), rt[r + '_realized'].fillna(0)):
            raise ValueError('Zone supply accounting mismatch')
        if not np.array_equal(rt[r + '_attempted'].fillna(0) - rt[r + '_realized'].fillna(0), rt[r + '_rejected'].fillna(0)):
            raise ValueError('Attempted/realized supply mismatch')
    if meta['statistics']['population'] != 100 + meta['statistics']['births'] - meta['statistics']['deaths']:
        raise ValueError('Population accounting mismatch')
    return ticks, rt, dt, life, schedule, frames


def review(root=ROOT, output=OUTPUT, phase='pilot'):
    root, output = Path(root), Path(output); rules = plan(root)
    is_calibration = phase == 'calibration'; spec = rules[phase]
    predecessor = ('validation.json', 'passed') if is_calibration else ('calibration_review.json', 'allowed')
    if not check_receipt(root, *predecessor):
        raise ValueError('Previous stage not accepted')
    rows, inputs, initial, matched_schedule = [], {}, {}, {}
    start, cpu = perf_counter(), process_time()
    for seed in spec['seeds']:
        for condition, interval in rules['conditions'].items():
            for mode in ('A',) if is_calibration else 'ABC':
                p = case_path(root, phase, condition, mode, seed); m, files = load(p); inputs[str(p)] = digest(p)
                tick, rt, dt, life, schedule, frames = integrity(p, m, files)
                first = initial.setdefault(seed, m['initial_agents_rng_sha256'])
                shared = matched_schedule.setdefault((condition, seed), m['schedule_sha256'])
                s = m['statistics']
                flags = {'complete': m['tick'] == spec['ticks'], 'viable': s['population'] >= spec['minimum_final_population'],
                    'enough_decisions': m['totals']['decisions'] >= spec['minimum_decisions'],
                    'food_consumed': s['food_consumed'] >= spec['minimum_each_resource_consumed'],
                    'water_consumed': s['water_consumed'] >= spec['minimum_each_resource_consumed'],
                    'initial_agents_rng_match': first == m['initial_agents_rng_sha256'], 'matched_schedule': shared == m['schedule_sha256'],
                    'physical_q_capacity': m['config']['simulation']['learning_memory_capacity'] == 256,
                    'vocal_q_capacity': m['config']['simulation']['vocal_learning_memory_capacity'] == 256,
                    'mode_correct': m['config']['social_learning']['mode'] == {'A': 'none', 'B': 'perception', 'C': 'memory'}[mode]}
                if is_calibration:
                    flags['population100_viable'] = int(tick.loc[tick.tick.eq(100), 'population'].iloc[0]) >= spec['minimum_population_100']
                    flags['temporal_productivity_changed'] = interval is None or (int(dt.transition.sum()) >= spec['minimum_dynamic_transitions'] and dt.weight_tv_change.sum() > 0)
                else:
                    flags['runtime_acceptable'] = m['runtime']['wall_seconds'] <= spec['maximum_case_wall_seconds']
                    flags['memory_acceptable'] = m['runtime']['peak_memory_bytes'] <= spec['maximum_process_peak_bytes']
                rows.append({'condition': condition, 'mode': mode, 'seed': seed, **flags, 'accepted': all(flags.values()),
                    'population': s['population'], 'decisions': m['totals']['decisions'], 'dense_frames': frames,
                    'transitions': int(dt.transition.sum()), 'productivity_tv_sum': dt.weight_tv_change.sum(),
                    'water_mean_stock': rt.water_stock.mean(), 'water_mean_effective_cells': rt.water_effective_cells.mean(),
                    'wall_seconds': m['runtime']['wall_seconds'], 'peak_memory_bytes': m['runtime']['peak_memory_bytes']})
    if is_calibration:
        audit = root / 'supply_audit.csv.gz'
        frame = pd.read_csv(audit)
        if frame.rejected.any(): raise ValueError('Resource-only supply failed')
        inputs[str(audit)] = digest(audit)
    frame = pd.DataFrame(rows)
    if len(frame) != spec['cases']: raise ValueError('Missing fixed pilot/calibration cases')
    target = output / phase / 'gate_checks.csv'; save_csv(target, frame); inputs[str(target)] = digest(target)
    result = {'version': '0.8.3', 'phase': phase, 'allowed': bool(frame.accepted.all()), 'cases': len(frame),
        'inputs': inputs, 'preregistration_sha256': digest(root / 'preregistration.json'), 'no_social_advantage_selection': True,
        'wall_seconds': perf_counter() - start, 'cpu_seconds': process_time() - cpu, 'peak_memory_bytes': peak()}
    save_json(root / (phase + '_review.json'), result)
    print(phase, 'allowed=', result['allowed'], '; cases=', len(frame), flush=True)
    return result


def tick_metrics(a, dt):
    sums = ['water_consumed', 'drink_attempt', 'failed_drink', 'moved', 'current_toward', 'former_toward',
            'in_current_patch', 'water_rich', 'water_present']
    g = a.groupby('tick', sort=True)
    result = g[sums].sum().rename(columns={'water_consumed': 'water', 'moved': 'moved_steps'})
    result['actual_decisions'] = g.sequence.size()
    result['actor_n'] = g.agent_id.nunique()
    for original, name in [('current_distance', 'mean_current_distance'), ('former_distance', 'mean_former_distance'),
                           ('visible_individuals', 'mean_visible_individuals'), ('age', 'mean_age'), ('generation', 'mean_generation'),
                           ('water_here', 'mean_origin_water_units')]:
        result[name] = g[original].mean()
        result[name + '_n'] = g[original].count()
    for original, name in [('water_interval_decisions', 'mean_completed_water_interval_decisions'),
                           ('water_interval_steps', 'mean_completed_water_interval_steps')]:
        if original in a:
            result[name] = g[original].mean()
            result[name + '_n'] = g[original].count()
    result['former_moved_n'] = a.moved.where(a.former_distance.notna(), 0).groupby(a.tick).sum()
    result['failed_drinking_when_others_visible'] = (a.failed_drink.eq(1) & a.visible_individuals.gt(0)).groupby(a.tick).sum()
    for i in range(11): result['B_' + str(i)] = a.b_token.eq(i).groupby(a.tick).sum()
    for i in range(6): result['RD_' + str(i)] = a.rd_token.eq(i).groupby(a.tick).sum()
    for i in range(8): result['action_' + str(i)] = a.action.eq(i).groupby(a.tick).sum()
    merged = dt.merge(result, left_on='tick', right_index=True, how='left', validate='one_to_one')
    if not np.array_equal(merged.decisions, merged.actual_decisions.fillna(0)):
        raise ValueError('Decision timestamps disagree with observer')
    count_columns = [c for c in result if not c.startswith('mean_') or c.endswith('_n')]
    merged[count_columns] = merged[count_columns].fillna(0)
    merged['water_per_decision'] = merged.water / merged.decisions.replace(0, np.nan)
    merged['first_state_fraction'] = merged.first_agent_states / merged.decisions.replace(0, np.nan)
    merged['masked_fraction'] = merged.masked / merged.decisions.replace(0, np.nan)
    merged['identified_fraction'] = merged.identified / merged.decisions.replace(0, np.nan)
    return merged


def window_metrics(series, a, schedule):
    windows, recovery = [], []
    if schedule.interval is None: return windows, recovery
    for transition in schedule.ticks[1:]:
        if transition > int(series.tick.max()): continue
        recovery.append(adaptation_latency(series, transition, schedule.interval))
        for name, (start, end) in transition_windows(transition, schedule.interval).items():
            frame = series[series.tick.between(start, end)]
            subset = a[a.tick.between(start, end)]
            n = int(frame.decisions.sum()); complete = frame.tick.tolist() == list(range(start, end + 1)) and n > 0
            row = {'transition_tick': transition, 'window': name, 'window_start': start, 'window_end': end,
                'expected_ticks': end - start + 1, 'observed_ticks': len(frame), 'complete': complete,
                'decisions': n, 'actor_n': subset.agent_id.nunique(), 'water': int(frame.water.sum()),
                'drink_attempts': int(frame.drink_attempt.sum()), 'failed_drinks': int(frame.failed_drink.sum()),
                'moved_steps': int(frame.moved_steps.sum()), 'former_moved_n': int(frame.former_moved_n.sum())}
            measures = {'water_per_decision': row['water'] / n if n else np.nan,
                'water_success_per_attempt': row['water'] / row['drink_attempts'] if row['drink_attempts'] else np.nan,
                'current_toward_per_moved': frame.current_toward.sum() / row['moved_steps'] if row['moved_steps'] else np.nan,
                'former_toward_per_moved': frame.former_toward.sum() / row['former_moved_n'] if row['former_moved_n'] else np.nan}
            for key in ('in_current_patch', 'water_rich', 'water_present', 'identified', 'masked', 'signals_emitted',
                        'first_agent_states', 'updates', 'occupancy_sum', 'exploratory'):
                measures[key + '_per_decision'] = frame[key].sum() / n if n else np.nan
            means = ['mean_current_distance', 'mean_former_distance', 'mean_visible_individuals', 'mean_age', 'mean_generation', 'mean_origin_water_units']
            means += [c for c in ('mean_completed_water_interval_decisions', 'mean_completed_water_interval_steps') if c in frame]
            for key in means:
                count = frame[key + '_n'].sum()
                measures[key] = (frame[key] * frame[key + '_n']).sum() / count if count else np.nan
                row[key + '_n'] = int(count)
            for key in [*['B_' + str(i) for i in range(11)], *['RD_' + str(i) for i in range(6)], *['action_' + str(i) for i in range(8)]]:
                measures[key + '_fraction'] = frame[key].sum() / n if n else np.nan
            choices = [json.loads(value) for value in frame.vocal_counts_json]
            if choices:
                counts = np.asarray(choices).sum(axis=0)
                if counts.sum() != n: raise ValueError('Vocal choice/window exposure mismatch')
                for i, count in enumerate(counts): measures['vocal_' + str(i) + '_fraction'] = count / n if n else np.nan
            row.update({key: value if complete else np.nan for key, value in measures.items()})
            row['missing_reason'] = '' if complete else 'incomplete_calendar_or_zero_decision_exposure'
            windows.append(row)
    return windows, recovery


def analyze(root=ROOT, output=OUTPUT):
    root, output = Path(root), Path(output); rules = plan(root)
    if not check_receipt(root, 'pilot_review.json', 'allowed'): raise ValueError('Primary analysis requires accepted pilot')
    start, cpu = perf_counter(), process_time()
    run_rows, series_rows, resource_rows, times, life_rows, visits, probes, memory, vocals = [], [], [], [], [], [], [], [], []
    transition_rows, latency_rows, intervals_out, inputs, runtime = [], [], [], {}, []
    for condition in rules['conditions']:
        for mode in rules['modes']:
            for seed in rules['primary_seeds']:
                p = case_path(root, 'primary', condition, mode, seed); m, files = load(p); inputs[str(p)] = digest(p)
                tick, rt, dt, life, schedule, frames = integrity(p, m, files)
                if m['tick'] != rules['horizon'] and m['statistics']['population'] > 0:
                    raise ValueError('Incomplete alive primary follow-up')
                a = pd.read_csv(files['acquisitions'], usecols=ORIGIN_COLUMNS)
                origin_integrity(a, schedule.width, schedule.height)
                a['rd_token'] = np.asarray(C_PAIRS)[a.c_token.to_numpy(), 1]
                patch_distances(a, schedule)
                intervals = acquisition_intervals(a)
                a['water_interval_decisions'] = np.nan
                a['water_interval_steps'] = np.nan
                a.loc[intervals.index, 'water_interval_decisions'] = intervals.own_decisions_since_water_or_birth
                a.loc[intervals.index, 'water_interval_steps'] = intervals.steps_since_water_or_birth
                per_tick = tick_metrics(a, dt)
                tag = {'condition': condition, 'mode': mode, 'seed': seed}
                actors = life[life.opportunities.gt(0)].copy()
                actors['water_rate'] = actors.water / actors.opportunities
                den = len(a); water = int(a.water_consumed.sum()); attempts = int(a.drink_attempt.sum()); moved = int(a.moved.sum())
                if den != m['totals']['decisions'] or water != m['statistics']['water_consumed'] or not np.isfinite(den):
                    raise ValueError('Actual acquisition/exposure mismatch')
                if life.water.sum() != water or life.food.sum() != a.food_consumed.sum():
                    raise ValueError('Life totals differ from actual decisions')
                t = m['totals']
                row = {**tag, **m['statistics'], **founder_survival(life, rules['horizon']), 'decisions': den,
                    'water_acquisitions': water, 'water_attempts': attempts, 'eligible_water_attempts': int((a.drink_attempt.eq(1) & a.water_here.gt(0)).sum()),
                    'failed_water_attempts': attempts - water, 'water_per_decision': water / den if den else np.nan,
                    'water_success_per_attempt': water / attempts if attempts else np.nan,
                    'actor_n': len(actors), 'individual_n': len(life), 'never_acting_newborns': int(life.opportunities.eq(0).sum()),
                    'mean_individual_water_rate': actors.water_rate.mean(), 'founder_water_rate': actors.loc[actors.founder.eq(1), 'water_rate'].mean(),
                    'mean_observed_lifetime_water': life.water.mean(), 'water_rate_gini': gini(actors.water_rate),
                    'newborn_censored': int(life.loc[life.founder.eq(0), 'censored'].sum()),
                    'newborn_mean_observed_followup': life.loc[life.founder.eq(0), 'duration'].mean(),
                    'moved_steps': moved, 'water_per_moved_step': water / moved if moved else np.nan,
                    'mean_steps_before_water': intervals.steps_since_water_or_birth.mean(),
                    'mean_own_decisions_before_water': intervals.own_decisions_since_water_or_birth.mean(),
                    'observed_water_interval_n': len(intervals), 'mean_current_distance': a.current_distance.mean(),
                    'mean_former_distance': a.former_distance.mean(), 'former_distance_n': a.former_distance.count(),
                    'current_patch_fraction': a.in_current_patch.mean(), 'water_rich_fraction': a.water_rich.mean(),
                    'water_present_fraction': a.water_present.mean(), 'mean_visible_individuals': a.visible_individuals.mean(),
                    'current_toward_per_moved': a.current_toward.sum() / moved if moved else np.nan,
                    'former_toward_per_moved': a.former_toward.sum() / int(a.loc[a.former_distance.notna(), 'moved'].sum()) if a.loc[a.former_distance.notna(), 'moved'].sum() else np.nan,
                    'failed_drinking_per_decision': (attempts - water) / den if den else np.nan,
                    'failed_drinking_when_others_visible': int((a.failed_drink.eq(1) & a.visible_individuals.gt(0)).sum()),
                    'first_state_fraction': t['first_agent_states'] / den, 'q_mean_state_visits': den / t['first_agent_states'],
                    'q_updates': t['updates'], 'q_mean_occupancy': t['occupancy_sum'] / den,
                    'q_evictions': t.get('evictions', 0), 'q_evictions_per_decision': t.get('evictions', 0) / den,
                    'emission_rate': t.get('signals_emitted', 0) / den, 'identified_fraction': t.get('identified', 0) / den,
                    'masked_fraction': t.get('masked', 0) / den, 'mean_vocal_q_rows_final': rt.mean_vocal_q_rows.iloc[-1],
                    'dense_frames': frames, 'actual_final_tick': m['tick'], 'extinct': m['statistics']['population'] == 0}
                for resource in ('food', 'water'):
                    for metric in ('attempted', 'realized', 'rejected', 'capacity_censored_expected'):
                        row[resource + '_' + metric] = rt[resource + '_' + metric].sum()
                    row[resource + '_mean_stock'] = rt[resource + '_stock'].mean()
                    row[resource + '_mean_effective_cells'] = rt[resource + '_effective_cells'].mean()
                    row[resource + '_mean_nonfull_tiles'] = rt[resource + '_eligible'].mean()
                for action in range(8): row['action_' + str(action) + '_fraction'] = a.action.eq(action).mean()
                distribution = pd.read_csv(files['distributions']); v = distribution[distribution.metric.eq('physical_state_visits')]
                if int((v.value * v['count']).sum()) != den:
                    raise ValueError('Q visitation histogram exposure mismatch')
                row['states_once_fraction'] = v.loc[v.value.eq(1), 'count'].sum() / v['count'].sum()
                run_rows.append(row)
                life_rows.append(life.assign(**tag)); visits.append(v.assign(**tag))
                probes.append(pd.read_csv(files['probes']).assign(**tag)); memory.append(pd.read_csv(files['memory_probes']).assign(**tag))
                vocals.append(pd.read_csv(files['vocal']).assign(**tag)); intervals_out.append(intervals.assign(**tag))
                series_rows.append(per_tick.assign(**tag)); resource_rows.append(rt.assign(**tag)); times.append(tick.assign(**tag))
                windows, latency = window_metrics(per_tick, a, schedule)
                transition_rows.extend({**tag, **r} for r in windows); latency_rows.extend({**tag, **r} for r in latency)
                runtime.append({**tag, **m['runtime'], 'dense_bytes': m['dense']['bytes'],
                    'decision_stream_bytes': sum(r['bytes'] for r in m['files'].values())})
                print('Analyzed', condition, mode, seed, 'decisions=', den, flush=True)
    runs = pd.DataFrame(run_rows)
    metrics = [c for c in runs.select_dtypes('number') if c != 'seed']
    paired, interaction = paired_effects(runs, PAIRED_METRICS)
    transitions = pd.DataFrame(transition_rows); latencies = pd.DataFrame(latency_rows)
    qualified = transitions[transitions.complete]
    exclusions = {'seed', 'transition_tick', 'window_start', 'window_end', 'expected_ticks', 'observed_ticks'}
    window_measures = [c for c in qualified.select_dtypes('number') if c not in exclusions]
    keys = ['condition', 'mode', 'seed', 'window']
    event_seed = qualified.groupby(keys, sort=True)[window_measures].mean().reset_index()
    counts = transitions.groupby(keys).agg(events=('complete', 'size'), complete_events=('complete', 'sum'),
        total_decisions=('decisions', 'sum'), total_actor_event_exposure=('actor_n', 'sum')).reset_index()
    event_seed = counts.merge(event_seed, on=keys, how='left', validate='one_to_one')
    latency_seed = latencies.groupby(['condition', 'mode', 'seed'], sort=True).agg(
        transitions=('status', 'size'), measured_lag_n=('latency', 'count'), mean_observed_lag=('latency', 'mean'),
        no_drop=('status', lambda x: int(x.eq('no_detectable_drop').sum())), recovered=('status', lambda x: int(x.eq('recovered').sum())),
        unrecovered=('status', lambda x: int(x.eq('no_recovery_by_bound').sum())),
        administrative=('status', lambda x: int(x.eq('administrative_unavailable').sum())),
        other_unavailable=('status', lambda x: int((~x.isin(['no_detectable_drop', 'recovered', 'no_recovery_by_bound', 'administrative_unavailable'])).sum()))).reset_index()
    tables = {'runs': runs, 'summary': summary(runs, ['condition', 'mode'], metrics),
        'paired_by_seed': paired, 'paired_summary': effect_summary(paired), 'interactions_by_seed': interaction,
        'interactions_summary': effect_summary(interaction), 'dynamic_timeseries': pd.concat(series_rows, ignore_index=True),
        'resource_timeseries': pd.concat(resource_rows, ignore_index=True), 'timeseries': pd.concat(times, ignore_index=True),
        'individuals': pd.concat(life_rows, ignore_index=True), 'state_visits': pd.concat(visits, ignore_index=True),
        'probes': pd.concat(probes, ignore_index=True), 'memory_probes': pd.concat(memory, ignore_index=True),
        'vocal_actions': pd.concat(vocals, ignore_index=True), 'water_intervals': pd.concat(intervals_out, ignore_index=True),
        'transition_windows': transitions, 'transition_seed_summary': event_seed,
        'transition_summary': summary(event_seed, ['condition', 'mode', 'window'], [c for c in event_seed.select_dtypes('number') if c != 'seed']),
        'adaptation_by_transition': latencies, 'adaptation_by_seed': latency_seed,
        'adaptation_summary': summary(latency_seed, ['condition', 'mode'], [c for c in latency_seed.select_dtypes('number') if c != 'seed']),
        'runtime_by_case': pd.DataFrame(runtime)}
    for name, frame in tables.items(): save_csv(output / 'primary' / (name + '.csv'), frame)
    save_json(output / 'primary/receipt.json', {'version': '0.8.3', 'cases': len(runs), 'inputs': inputs,
        'preregistration_sha256': digest(root / 'preregistration.json'), 'independent_unit': 'ecological seed, n=3 per condition; paired raw seeds retained',
        'wall_seconds': perf_counter() - start, 'cpu_seconds': process_time() - cpu, 'peak_memory_bytes': peak(),
        'files': {name: digest(output / 'primary' / (name + '.csv')) for name in tables},
        'limitations': 'Total mode effects include learning-state fragmentation, cohort/population/saturation feedback. Descriptive patch tracking and lag do not identify social motivation or cognition. No predictive-model study, social reward or semantic signals.'})
    print(runs[['condition', 'mode', 'seed', 'water_per_decision', 'mean_individual_water_rate', 'founder_rmst', 'population']].to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=OUTPUT); p.add_argument('--phase', choices=('calibration_review', 'pilot_review', 'primary'), required=True)
    a = p.parse_args()
    try:
        if a.phase == 'primary': analyze(a.root, a.output)
        else: review(a.root, a.output, a.phase.removesuffix('_review'))
    except (ValueError, OSError, KeyError) as error: p.error(str(error))


if __name__ == '__main__': main()
