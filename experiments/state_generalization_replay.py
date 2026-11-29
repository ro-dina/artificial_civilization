"""Bounded same-experience comparison using archived D0/D2 founder histories."""
from collections import Counter
from hashlib import sha256
from random import Random
from pathlib import Path
import argparse
import json

import pandas as pd

from agents.learning import LearningBrain, Physiology, Transition
from agents.shared_learning import SharedLearningBrain
from config import Config
from experiments.auditory_policy import frozen
from experiments.dynamic_resource_study import load
from experiments.future_resource_io import digest, save_csv, save_json
from experiments.state_generalization_study import ROOT, OUTPUT, plan
from simulation.controls_observer import C_PAIRS


def immutable(value):
    return tuple(map(immutable, value)) if isinstance(value, list) else value


def replay(frame, architecture, mode, cfg):
    brains = {}
    seen = {}
    sums = Counter()
    body = Physiology(0, 0, 0, True)  # Rewards are recorded; never recomputed from this placeholder.
    for row in frame.itertuples(index=False):
        x = row.x_key
        suffix = () if mode == 'A' else (int(row.b_token),) if mode == 'B' else C_PAIRS[int(row.c_token)]
        state = x + suffix
        identity = int(row.agent_id)
        if identity not in brains:
            rng = Random(f'replay:{identity}')
            brains[identity] = (LearningBrain(rng, cfg) if architecture == 'Q0' else
                SharedLearningBrain(rng, cfg, {'A': 'none','B': 'perception','C': 'memory'}[mode]))
            seen[identity] = set()
        brain = brains[identity]
        if brain._pending is not None:
            next_values = brain._prediction(state)
            brain._update(max(next_values) if next_values is not None else 0.0)
        novel = state not in seen[identity]
        seen[identity].add(state)
        values = brain._remember(state)
        sums['decisions'] += 1
        sums['first_full'] += int(novel)
        sums['nonzero_prediction'] += int(any(values))
        sums['first_full_nonzero'] += int(novel and any(values))
        sums['sum_choice_q'] += values[row.action]
        brain._pending = Transition(state, int(row.action), body, float(row.reward))
        if row.terminal:
            brain._update(0., terminal=True)
            sums['terminal'] += 1
    pending = sum(brain._pending is not None for brain in brains.values())
    updates = sum(brain.learning_updates for brain in brains.values())
    if updates + pending != len(frame):
        raise ValueError('Replay lost transitions or fabricated a final update')
    payload = tuple((key, frozen(vars(brain))) for key, brain in sorted(brains.items()))
    return {**sums, 'updates': updates, 'pending': pending, 'founders': len(brains),
        'first_full_nonzero': sums['first_full_nonzero'], 'nonzero_prediction': sums['nonzero_prediction'],
        'terminal': sums['terminal'], 'fingerprint': sha256(json.dumps(payload, separators=(',', ':')).encode()).hexdigest()}


def run(root=ROOT, output=OUTPUT):
    spec = plan(root)['design']['replay']
    archive = Path('data/dynamic_resource_v083/primary')
    results, inputs = [], {}
    for condition in ('D0','D2'):
        for mode in 'BC':
            path = archive / f'{condition}_{mode}_seed_30.csv.gz.metadata.json'
            meta, files = load(path)
            if meta['tick'] < spec['ticks']:
                raise ValueError('Archive does not contain complete specified replay horizon')
            low, high = spec['founder_ids']
            catalog = pd.read_csv(files['states']).set_index('base_id').key_json
            keys = {i: immutable(json.loads(value)) for i, value in catalog.items()}
            columns = ['sequence','agent_id','tick','own_index','base_id','b_token','c_token','action','reward','terminal']
            accepted = []
            for chunk in pd.read_csv(files['acquisitions'], usecols=columns, chunksize=20000, float_precision='round_trip'):
                accepted.append(chunk[chunk.tick.le(spec['ticks']) & chunk.agent_id.between(low, high)])
                if chunk.tick.max() > spec['ticks']:
                    break
            frame = pd.concat(accepted, ignore_index=True)
            frame['x_key'] = frame.base_id.map(keys)
            if frame.sequence.duplicated().any() or not frame.sequence.is_monotonic_increasing:
                raise ValueError('Archive replay order invalid')
            lives = pd.read_csv(files['individuals']).set_index('agent_id')
            for identity in range(low, high + 1):
                g = frame[frame.agent_id.eq(identity)]
                life = lives.loc[identity]
                duration = min(int(life.duration), spec['ticks'])
                if life.founder != 1 or g.own_index.tolist() != list(range(duration)) or g.tick.tolist() != list(range(1, duration + 1)):
                    raise ValueError('Missing replay history')
                expected_terminal = int(not life.censored and life.duration <= spec['ticks'])
                if g.terminal.tolist() != [0] * (duration - 1) + [expected_terminal]:
                    raise ValueError('Invalid replay terminal/follow-up')
            inputs[str(path)] = digest(path)
            for key in ('acquisitions','states','individuals'):
                inputs[str(files[key])] = digest(files[key])
            for architecture in ('Q0','Q1'):
                cfg = Config(**meta['config']['simulation'])
                result = replay(frame, architecture, mode, cfg)
                if result != replay(frame, architecture, mode, cfg):
                    raise ValueError('Replay not deterministic')
                results.append({'condition': condition, 'mode': mode, 'architecture': architecture,
                    'seed': 30, 'ticks': spec['ticks'], **result})
    path = output / 'replay.csv'
    save_csv(path, pd.DataFrame(results))
    save_json(output / 'replay_receipt.json', {'passed': True, 'inputs': inputs,
        'sources': {__file__: digest(__file__)}, 'table': str(path), 'sha256': digest(path),
        'interpretation': 'Fixed archived actions/outcomes. Every alive cutoff row remains pending. No off-policy rollout or causal survival estimate.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    run(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
