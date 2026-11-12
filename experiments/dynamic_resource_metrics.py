"""Frozen v083 outcome definitions; ecological seeds, not decisions, replicate."""
import numpy as np
import pandas as pd

from experiments.analyze_resource_ecology import founder_survival, gini, summary


def transition_windows(tick, interval):
    if type(interval) is not int or interval < 25:
        raise ValueError('Study transition windows require interval>=25')
    return {'before': (tick - 10, tick - 1), 'immediate': (tick, tick + 4),
            'intermediate': (tick + 5, tick + 14), 'late': (tick + interval - 10, tick + interval - 1)}


def adaptation_latency(ticks, transition, interval):
    """First 5-tick water/decision rate >=90% of prior10 rate, bounded to offset24.

    No drop at first5 is status no_detectable_drop/lag0, not inferred learning.
    Missing follow-up never becomes non-recovery or a fabricated recovery time.
    """
    if ticks.tick.duplicated().any():
        raise ValueError('Duplicate calendar tick')
    data = ticks.set_index('tick')
    limit = min(24, interval - 1)
    pre = data.reindex(range(transition - 10, transition))
    result = {'transition_tick': transition, 'bound': limit, 'baseline_decisions': int(pre.decisions.sum()),
              'baseline_water': int(pre.water.sum()), 'baseline_rate': np.nan, 'latency': np.nan,
              'followup_ticks': int(data.index.isin(range(transition, transition + limit + 1)).sum())}
    if pre[['decisions', 'water']].isna().any().any() or result['baseline_decisions'] < 50:
        return {**result, 'status': 'insufficient_baseline'}
    baseline = result['baseline_water'] / result['baseline_decisions']
    result['baseline_rate'] = baseline
    if baseline == 0:
        return {**result, 'status': 'no_positive_baseline'}
    for end in range(4, limit + 1):
        block = data.reindex(range(transition + end - 4, transition + end + 1))
        if block[['decisions', 'water']].isna().any().any():
            return {**result, 'status': 'administrative_unavailable'}
        opportunities = int(block.decisions.sum())
        if opportunities < 50:
            return {**result, 'status': 'insufficient_followup_exposure'}
        if block.water.sum() / opportunities >= .9 * baseline:
            return {**result, 'latency': 0 if end == 4 else end,
                    'status': 'no_detectable_drop' if end == 4 else 'recovered'}
    return {**result, 'status': 'no_recovery_by_bound'}


def origin_integrity(decisions, width, height):
    required = ['sequence', 'tick', 'agent_id', 'own_index', 'birth_tick', 'age', 'x', 'y', 'post_x', 'post_y',
                'action', 'water_here', 'water_consumed', 'food_consumed', 'terminal']
    if decisions[required].isna().any().any():
        raise ValueError('Missing actual origin/outcome fields')
    if not np.isfinite(decisions[required].to_numpy()).all() or (decisions[required] % 1).ne(0).any().any():
        raise ValueError('Actual origin/outcome fields must be finite integers')
    if decisions.sequence.duplicated().any() or decisions.duplicated(['agent_id', 'own_index']).any():
        raise ValueError('Repeated actual decision')
    if not np.array_equal(decisions.sequence.to_numpy(), np.arange(len(decisions))):
        raise ValueError('Missing ordered decision history')
    for x, y in [('x', 'y'), ('post_x', 'post_y')]:
        if not (decisions[x].between(0, width - 1) & decisions[y].between(0, height - 1)).all():
            raise ValueError('Invalid decision coordinates')
    if not (decisions.tick - decisions.birth_tick - 1 == decisions.own_index).all() or not (decisions.age == decisions.own_index).all():
        raise ValueError('Newborn/origin decision eligibility mismatch')
    if not np.array_equal(decisions.water_consumed.to_numpy(), (decisions.action.eq(5) & decisions.water_here.gt(0)).astype(int)):
        raise ValueError('Water acquisition differs from actual drinking outcome')
    expected = decisions.groupby('agent_id', sort=False).own_index.agg(['min', 'max', 'count'])
    if not ((expected['min'] == 0) & (expected['max'] + 1 == expected['count'])).all():
        raise ValueError('Incomplete individual history')


def patch_distances(decisions, schedule):
    """Diagnostic distances to footprint, at actual pre/post positions; no future input."""
    size = len(decisions)
    distances = {name: np.full(size, np.nan) for name in ('current_distance', 'former_distance', 'post_current_distance', 'post_former_distance')}
    epochs = np.searchsorted(np.asarray(schedule.ticks), decisions.tick.to_numpy(), side='right') - 1
    x, y, px, py = [decisions[c].to_numpy() for c in ('x', 'y', 'post_x', 'post_y')]
    for epoch in np.unique(epochs):
        mask = epochs == epoch
        for former, name in ((False, 'current'), (True, 'former')):
            index = epoch - int(former)
            if index < 0:
                continue
            centers = schedule.centers[index]
            for xx, yy, prefix in ((x, y, ''), (px, py, 'post_')):
                d = np.min([np.maximum(np.abs(xx[mask] - cx), np.abs(yy[mask] - cy)) for cx, cy in centers], axis=0)
                distances[prefix + name + '_distance'][mask] = np.maximum(0, d - schedule.radius)
    for name, values in distances.items():
        decisions[name] = values
    moved = decisions.x.ne(decisions.post_x) | decisions.y.ne(decisions.post_y)
    decisions['moved'] = moved.astype(int)
    for name in ('current', 'former'):
        decisions[name + '_toward'] = (moved & decisions['post_' + name + '_distance'].lt(decisions[name + '_distance'])).astype(int)
        decisions[name + '_away'] = (moved & decisions['post_' + name + '_distance'].gt(decisions[name + '_distance'])).astype(int)
    decisions['in_current_patch'] = decisions.current_distance.eq(0).astype(int)
    decisions['water_rich'] = decisions.water_here.ge(3).astype(int)
    decisions['water_present'] = decisions.water_here.gt(0).astype(int)
    decisions['drink_attempt'] = decisions.action.eq(5).astype(int)
    decisions['failed_drink'] = (decisions.action.eq(5) & decisions.water_consumed.eq(0)).astype(int)
    return decisions


def acquisition_intervals(decisions):
    """Actual first/successive water intervals; death/end gaps remain unobserved."""
    moved = decisions['moved']
    cumulative_moves = moved.groupby(decisions.agent_id, sort=False).cumsum()
    success = decisions.water_consumed.gt(0)
    water = decisions.loc[success, ['agent_id', 'tick', 'own_index']].copy()
    water['cumulative_moves'] = cumulative_moves[success]
    water['own_decisions_since_water_or_birth'] = water.own_index.groupby(water.agent_id).diff().fillna(water.own_index + 1)
    water['steps_since_water_or_birth'] = water.cumulative_moves.groupby(water.agent_id).diff().fillna(water.cumulative_moves)
    return water


def paired_effects(runs, metrics):
    """Explicit missing pairs; never align by file order or pool decision counts."""
    if runs.duplicated(['condition', 'mode', 'seed']).any():
        raise ValueError('Duplicate ecological replication')
    rows = []
    for condition in ('D0', 'D1', 'D2', 'D3'):
        for seed in sorted(runs.seed.unique()):
            for a, b in [('B', 'A'), ('C', 'A'), ('C', 'B')]:
                left = runs[runs.condition.eq(condition) & runs['mode'].eq(a) & runs.seed.eq(seed)]
                right = runs[runs.condition.eq(condition) & runs['mode'].eq(b) & runs.seed.eq(seed)]
                for metric in metrics:
                    va = left.iloc[0][metric] if len(left) else np.nan
                    vb = right.iloc[0][metric] if len(right) else np.nan
                    rows.append({'condition': condition, 'seed': seed, 'contrast': a + '-' + b, 'metric': metric,
                                 'left': va, 'right': vb, 'difference': va - vb,
                                 'left_decisions': left.iloc[0].decisions if len(left) else np.nan,
                                 'right_decisions': right.iloc[0].decisions if len(right) else np.nan,
                                 'missing': bool(pd.isna(va) or pd.isna(vb))})
    paired = pd.DataFrame(rows)
    interactions = []
    for (seed, contrast, metric), group in paired.groupby(['seed', 'contrast', 'metric'], sort=True):
        base = group[group.condition.eq('D0')].difference.iloc[0]
        for row in group.itertuples(index=False):
            if row.condition != 'D0':
                interactions.append({'condition': row.condition, 'seed': seed, 'contrast': contrast, 'metric': metric,
                                     'difference': row.difference - base, 'missing': bool(pd.isna(row.difference) or pd.isna(base))})
    return paired, pd.DataFrame(interactions)


def effect_summary(paired):
    return paired.groupby(['condition', 'contrast', 'metric'], sort=True).difference.agg(
        mean='mean', std='std', min='min', max='max', n='count',
        positive=lambda v: int(v.gt(0).sum()), negative=lambda v: int(v.lt(0).sum()),
        zero=lambda v: int(v.eq(0).sum()), missing=lambda v: int(v.isna().sum())).reset_index()
