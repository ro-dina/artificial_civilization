"""Bounded, exclusive v083 validation/calibration/pilot/primary CLI."""
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from random import Random
from time import perf_counter, process_time
import argparse
import hashlib
import json

from config import Config
from simulation.simulation import Simulation
from simulation.dense_resources import DenseResourceWriter
from simulation.dynamic_resource_observer import DynamicResourceObserver, open_writer, paths, SCHEMAS
from world.world import World
from world.resource_ecology import ResourceEcology
from world.dynamic_resources import DynamicResourceConfig, DynamicResourceEcology, PatchSchedule
from experiments.dense_resource_study import settings
from experiments.resource_ecology_experiments import ecology_config, fingerprint, initial_agents, peak
from experiments.social_learning_experiments import fingerprints
from experiments.social_verification import digest as state_digest
from experiments.future_resource_io import digest, save_json, save_csv

ROOT = Path('data/dynamic_resource_v083')
OUTPUT = Path('analysis/dynamic_resource_v083')
DESIGN = Path(__file__).with_name('dynamic_resource_design.json')


def source_hashes():
    sources = [Path('config.py'), Path('main.py'), DESIGN, Path(__file__),
               Path(__file__).with_name('dynamic_resource_metrics.py'), Path(__file__).with_name('dynamic_resource_analysis.py')]
    for directory in ('world', 'agents', 'systems', 'simulation'):
        sources.extend(sorted(Path(directory).glob('*.py')))
    return {str(p): digest(p) for p in sources}


def plan(root=ROOT):
    frozen = json.loads((Path(root) / 'preregistration.json').read_text())
    if frozen['design_sha256'] != digest(DESIGN) or frozen['source_sha256'] != source_hashes():
        raise ValueError('Frozen design/scientific source changed; preserve original and document any correction')
    return frozen['design']


def schedule_for(seed, condition, rules=None):
    rules = rules if rules is not None else json.loads(DESIGN.read_text())
    cfg = Config.evolution(brain='learning', random_seed=seed, max_ticks=rules['horizon'])
    eco = ecology_config('E0' if condition == 'E0' else 'E2')
    dynamic = DynamicResourceConfig(rules['conditions'].get(condition), rules['geometry']['step_cells'], rules['geometry']['schedule_horizon'])
    return PatchSchedule.generate(cfg, eco, dynamic)


def preregister(root=ROOT):
    root = Path(root); rules = json.loads(DESIGN.read_text())
    if (root / 'preregistration.json').exists():
        raise ValueError('Refusing preregistration overwrite')
    schedules = {}
    seeds = sorted({0, *rules['calibration']['seeds'], *rules['pilot']['seeds'], *rules['primary_seeds']})
    for seed in seeds:
        for condition in (*rules['conditions'], 'E0', 'E2'):
            schedule = schedule_for(seed, condition, rules)
            path = root / 'schedules' / f'{condition}_seed_{seed}.json'
            save_json(path, {'schedule_sha256': schedule.checksum(), **schedule.payload()})
            schedules[str(path)] = digest(path)
    save_json(root / 'preregistration.json', {'version': '0.8.3', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'chronology': 'Design, outcomes, windows, gates and exogenous schedules frozen before new v083 validation/calibration/pilot/primary runs.',
        'design': rules, 'design_sha256': digest(DESIGN), 'source_sha256': source_hashes(), 'schedules': schedules})


def case_path(root, phase, condition, mode, seed):
    return Path(root) / phase / f'{condition}_{mode}_seed_{seed}.csv.gz.metadata.json'


def check_receipt(root, name, key):
    root = Path(root); plan(root)
    path = root / name
    if not path.exists():
        return False
    data = json.loads(path.read_text())
    if data['preregistration_sha256'] != digest(root / 'preregistration.json'):
        raise ValueError('Gate design changed')
    for p, expected in data['inputs'].items():
        if digest(p) != expected:
            raise ValueError('Gate evidence changed')
    return bool(data[key])


def run_one(root, phase, condition, mode, seed, ticks, observed=True):
    root = Path(root); rules = plan(root)
    if mode not in ('A', 'B', 'C') or type(ticks) is not int or ticks < 1 or ticks > 500:
        raise ValueError('Bounded A/B/C recording required')
    if phase in ('calibration', 'pilot', 'primary'):
        expected = rules['primary_seeds'] if phase == 'primary' else rules[phase]['seeds']
        horizon = rules['horizon'] if phase == 'primary' else rules[phase]['ticks']
        if seed not in expected or ticks != horizon or phase == 'calibration' and mode != 'A':
            raise ValueError('Unregistered seed/horizon/mode')
        gate, key = ('validation.json', 'passed') if phase == 'calibration' else ('calibration_review.json', 'allowed') if phase == 'pilot' else ('pilot_review.json', 'allowed')
        if not check_receipt(root, gate, key): raise ValueError('Previous stage has not passed')
    elif phase == 'legacy':
        if seed != 0 or ticks != 100: raise ValueError('Only fixed archived controls allowed')
    elif phase in ('validation_off', 'validation_on', 'validation_repeat'):
        if seed != 0 or [condition, mode, ticks] not in rules['validation']['dynamic_cases']:
            raise ValueError('Unregistered short validation case')
    else:
        raise ValueError('Unregistered study phase')
    if condition not in rules['conditions'] and not (phase == 'legacy' and condition in ('E0', 'E2')):
        raise ValueError('Unregistered ecology')
    cfg = Config.evolution(brain='learning', random_seed=seed, max_ticks=ticks)
    eco = ecology_config('E0' if condition == 'E0' else 'E2')
    dynamic = DynamicResourceConfig(rules['conditions'].get(condition), rules['geometry']['step_cells'], rules['geometry']['schedule_horizon'])
    schedule = schedule_for(seed, condition, rules)
    schedule_file = root / 'schedules' / f'{condition}_seed_{seed}.json'
    saved = json.loads(schedule_file.read_text())
    frozen = json.loads((root / 'preregistration.json').read_text())
    if saved['schedule_sha256'] != schedule.checksum() or digest(schedule_file) != frozen['schedules'][str(schedule_file)]:
        raise ValueError('Exogenous schedule changed')
    meta_path = case_path(root, phase, condition, mode, seed)
    if meta_path.exists(): raise ValueError('Refusing completed run overwrite')
    csv = meta_path.with_name(meta_path.name[:-len('.metadata.json')])
    binary = csv.with_name(csv.name[:-7] + '.resources.u8.gz')
    start, cpu = perf_counter(), process_time()
    action = hashlib.sha256(); count = 0
    def event(event):
        nonlocal count
        if event.kind != 'agent_step': return
        d = event.details; after = d['after']; count += 1
        action.update(json.dumps((event.tick, event.agent_id, event.x, event.y, d['action'], d['signal_emitted'],
            after['x'], after['y'], after['age'], after['hunger'], after['thirst'], after['energy'], after['alive']), separators=(',', ':')).encode())
    checkpoints, actions = {}, {0: hashlib.sha256().hexdigest()}
    with ExitStack() as stack:
        writer = open_writer(stack, csv) if observed else None
        dense = stack.enter_context(DenseResourceWriter(binary, cfg)) if observed else None
        observer = DynamicResourceObserver(writer, mode, condition, schedule, dense) if observed else None
        sim = Simulation(cfg, **settings(mode), resource_ecology=eco, dynamic_resource=dynamic,
            social_learning_observer=observer, resource_observer=observer, event_sink=None if observed else event)
        if dynamic.interval is not None and sim.resource_system.schedule.checksum() != schedule.checksum():
            raise ValueError('Runtime schedule differs from frozen exogenous schedule')
        initial = fingerprints(sim, True); agent_initial = initial_agents(sim); checkpoints[0] = fingerprint(sim)
        extra = {t + offset for t in schedule.ticks[1:] for offset in (-1, 0, 1)} if phase.startswith('validation') else set()
        for _ in range(ticks):
            if not sim.population: break
            sim.step()
            if sim.tick % 100 == 0 or sim.tick in extra:
                checkpoints[sim.tick] = fingerprint(sim)
                actions[sim.tick] = observer.action_digest.hexdigest() if observed else action.hexdigest()
            if sim.tick % 100 == 0:
                print(f'{phase} {condition}/{mode} seed={seed} tick={sim.tick} population={sim.population}', flush=True)
        checkpoints[sim.tick] = fingerprint(sim)
        actions[sim.tick] = observer.action_digest.hexdigest() if observed else action.hexdigest()
        final = state_digest(sim)
        if observed: observer.finish(sim)
    proof = {'initial_ecology': initial, 'checkpoints': checkpoints, 'action_checkpoints': actions, 'ecological_final': final}
    legacy = None
    if phase == 'legacy':
        old = Path('data/resource_ecology_v080/pilot') / f'{condition}_{mode}_seed_{seed}.csv.gz.metadata.json'
        previous = json.loads(old.read_text())
        if json.loads(json.dumps(proof)) != previous['fingerprints'] or asdict(sim.statistics) != previous['statistics'] or observer.action_digest.hexdigest() != previous['action_sha256']:
            raise ValueError('Exact archived static world/Q/LRU/pending/RNG/actions/statistics regression')
        legacy = {'file': str(old), 'sha256': digest(old), 'complete_exact': True}
    if observed:
        if writer.counts['acquisitions'] != observer.total['decisions'] or writer.counts['individuals'] != cfg.initial_population + sim.statistics.births:
            raise ValueError('Incomplete actual decisions/lives')
        if observer.resource_totals['water'] != sim.statistics.water_consumed or observer.resource_totals['food'] != sim.statistics.food_consumed:
            raise ValueError('Actual resource accounting mismatch')
        if observer.total['updates'] != sim.statistics.total_learning_updates:
            raise ValueError('Q update accounting mismatch')
    outputs = paths(csv) if observed else {}
    payload = {'version': '0.8.3', 'completed': True, 'condition': condition, 'mode': mode, 'seed': seed, 'phase': phase, 'tick': sim.tick,
        'config': {'simulation': asdict(cfg), 'resource_ecology': asdict(eco), 'dynamic_resource': asdict(dynamic),
            'social': asdict(sim.social_config), 'social_policy': asdict(sim.social_policy), 'social_learning': asdict(sim.social_learning)},
        'schedule_file': str(schedule_file), 'schedule_sha256': schedule.checksum(), 'schedule_file_sha256': digest(schedule_file),
        'geometry': asdict(schedule.geometry(0)), 'statistics': asdict(sim.statistics), 'totals': dict(observer.total) if observed else {'decisions': count},
        'resource_totals': dict(observer.resource_totals) if observed else {}, 'initial_agents_rng_sha256': agent_initial,
        'fingerprints': proof, 'action_sha256': observer.action_digest.hexdigest() if observed else action.hexdigest(), 'legacy_comparison': legacy,
        'files': {k: {'file': p.name, 'sha256': digest(p), 'bytes': p.stat().st_size, 'records': writer.counts[k]} for k, p in outputs.items()},
        'schemas': SCHEMAS if observed else {}, 'dense': json.loads(Path(str(binary) + '.json').read_text()) if observed else None,
        'runtime': {'wall_seconds': perf_counter() - start, 'cpu_seconds': process_time() - cpu, 'peak_memory_bytes': peak()},
        'preregistration_sha256': digest(root / 'preregistration.json'), 'source_sha256': source_hashes()}
    save_json(meta_path, payload)
    return meta_path


def load(path):
    path = Path(path); m = json.loads(path.read_text())
    if m.get('version') != '0.8.3' or not m.get('completed'):
        raise ValueError('Completed v083 recording required')
    for r in m['files'].values():
        if Path(r['file']).name != r['file'] or digest(path.parent / r['file']) != r['sha256']:
            raise ValueError('Diagnostic checksum mismatch')
    if digest(m['schedule_file']) != m['schedule_file_sha256']:
        raise ValueError('Schedule file checksum mismatch')
    return m, {k: path.parent / r['file'] for k, r in m['files'].items()}


def validate(root=ROOT):
    root = Path(root); rules = plan(root); start = perf_counter(); records, inputs = [], {}
    for condition, mode, ticks in rules['validation']['dynamic_cases']:
        cases = [run_one(root, phase, condition, mode, 0, ticks, observed)
                 for phase, observed in (('validation_off', False), ('validation_on', True), ('validation_repeat', True))]
        a, b, c = [json.loads(p.read_text()) for p in cases]
        for field in ('fingerprints', 'action_sha256', 'statistics'):
            if a[field] != b[field] or b[field] != c[field]:
                raise ValueError('Passive observation changed complete simulation state/RNG/actions')
        if b['dense']['sha256'] != c['dense']['sha256'] or any(b['files'][k]['sha256'] != c['files'][k]['sha256'] for k in b['files']):
            raise ValueError('Repeat diagnostic bytes differ')
        records.append({'condition': condition, 'mode': mode, 'on_off_complete_exact': True, 'repeated_streams_exact': True})
        inputs.update({str(p): digest(p) for p in cases})
    for ecology in rules['validation']['archived_ecologies']:
        for mode in rules['validation']['archived_modes']:
            p = run_one(root, 'legacy', ecology, mode, 0, rules['validation']['archived_ticks'])
            inputs[str(p)] = digest(p); records.append({'condition': ecology, 'mode': mode, 'archived_complete_exact': True})
    save_json(root / 'validation.json', {'passed': True, 'records': records, 'inputs': inputs,
        'preregistration_sha256': digest(root / 'preregistration.json'), 'wall_seconds': perf_counter() - start, 'peak_memory_bytes': peak()})


def supply_audit(root=ROOT):
    import pandas as pd
    root = Path(root); rules = plan(root); rows = []
    for seed in rules['supply_audit']['seeds']:
        for regime in rules['supply_audit']['regimes']:
            for condition, interval in rules['conditions'].items():
                cfg = Config.evolution(random_seed=seed); eco = ecology_config('E2')
                dynamic = DynamicResourceConfig(interval, rules['geometry']['step_cells'], rules['horizon'])
                system = DynamicResourceEcology(cfg, eco, dynamic) if interval else ResourceEcology(cfg, eco)
                world = World.generate(cfg, Random(f'{seed}:world')); system.initialize(world)
                rngs = [Random(f'{seed}:regeneration:{r}') for r in ('food', 'water')]
                removed = {'food': 0, 'water': 0}; generated = {'food': 0, 'water': 0}
                for tick in range(1, rules['supply_audit']['ticks'] + 1):
                    tiles = [t for row in world.tiles for t in row]
                    if regime == 'reset_empty':
                        for r in removed:
                            removed[r] += sum(getattr(t, r) for t in tiles)
                            for tile in tiles: setattr(tile, r, 0)
                    gains = system.regenerate(world, *rngs)
                    for r, gain, rng in zip(('food', 'water'), gains, rngs):
                        generated[r] += gain; stock = sum(getattr(t, r) for t in tiles)
                        if stock != getattr(cfg, 'initial_' + r) + generated[r] - removed[r]:
                            raise ValueError('Resource-only mass balance failed')
                        if any(not 0 <= getattr(t, r) <= getattr(cfg, r + '_capacity') for t in tiles):
                            raise ValueError('Resource-only capacity failure')
                        info = system.last_supply
                        rows.append({'seed': seed, 'regime': regime, 'condition': condition, 'tick': tick, 'resource': r,
                            'eligible': info[r + '_eligible'], 'attempted': info[r + '_attempted'], 'realized': gain,
                            'rejected': info[r + '_rejected'], 'stock': stock, 'withdrawn_cumulative': removed[r],
                            'budget_rng_sha256': hashlib.sha256(repr(rng.getstate()).encode()).hexdigest()})
    frame = pd.DataFrame(rows)
    for (seed, tick, r), group in frame[frame.regime.eq('reset_empty')].groupby(['seed', 'tick', 'resource']):
        if any(group[c].nunique() != 1 for c in ('eligible', 'attempted', 'realized', 'budget_rng_sha256')):
            raise ValueError('Equal-eligibility supply coupling failed')
    if frame.rejected.any(): raise ValueError('Positive-background offers unexpectedly rejected')
    path = root / 'supply_audit.csv.gz'
    if path.exists(): raise ValueError('Refusing supply-audit overwrite')
    frame.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0}, float_format='%.12g')
    return path


def run_phase(root, phase, seeds=None):
    rules = plan(root)
    expected = rules['calibration']['seeds'] if phase == 'calibration' else rules['pilot']['seeds'] if phase == 'pilot' else rules['primary_seeds']
    seeds = expected if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds) or any(s not in expected for s in seeds):
        raise ValueError('Frozen distinct phase seed set required')
    gate, key = ('validation.json', 'passed') if phase == 'calibration' else ('calibration_review.json', 'allowed') if phase == 'pilot' else ('pilot_review.json', 'allowed')
    if not check_receipt(root, gate, key): raise ValueError('Previous stage has not passed')
    ticks = rules['calibration']['ticks'] if phase == 'calibration' else rules['pilot']['ticks'] if phase == 'pilot' else rules['horizon']
    for seed in sorted(seeds):
        for condition in rules['conditions']:
            for mode in ('A',) if phase == 'calibration' else 'ABC':
                run_one(root, phase, condition, mode, seed, ticks)
    if phase == 'calibration' and set(seeds) == set(expected):
        supply_audit(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--phase', choices=('preregister', 'validate', 'calibration', 'pilot', 'primary'), required=True)
    parser.add_argument('--seeds', nargs='+', type=int)
    args = parser.parse_args()
    try:
        if args.phase == 'preregister': preregister(args.root)
        elif args.phase == 'validate': validate(args.root)
        else: run_phase(args.root, args.phase, args.seeds)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == '__main__': main()
