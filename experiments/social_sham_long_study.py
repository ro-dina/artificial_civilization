"""Freeze and run the six authorized D2 sham-validity cases."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time
import csv
import gzip
import io
import json
import re
import sys

from config import Config
from experiments.choice_ablation_study import IDENTITY_KEYS, head
from experiments.dense_resource_study import settings
from experiments.future_resource_io import digest, save_json, verify_hashes
from experiments.resource_ecology_experiments import ecology_config, fingerprint, peak
from experiments.social_learning_experiments import fingerprints
from experiments.social_sham_analysis import audit_case
from experiments.social_sham_pressure import PRESSURE_FIELDS, PressureObserver
from experiments.social_sham_study import ShamReference, case as historical_case
from experiments.social_verification import digest as state_digest
from experiments.state_generalization_study import schedule_for
from simulation.shared_learning_observer import EDGES, StudyWriter
from simulation.simulation import Simulation
from world.dynamic_resources import DynamicResourceConfig

ROOT = Path('data/social_sham_long_v086')
DESIGN = Path('experiments/social_sham_long_design.json')
OLD_FOLDER = Path('data/social_sham_v086_retry')


def read(path):
    return json.loads(path.read_text())


def prepare(root, previous):
    if root.exists():
        raise ValueError('Refusing an existing study directory')
    design = read(DESIGN)
    delivery = previous / 'analysis/social_sham_v086/delivery_manifest.json'
    manifest = read(delivery)
    if manifest['report_commit'] != design['base_commit']:
        raise ValueError('Wrong short-study archive')
    retained = ('preregistration.json', 'reference.json', 'technical_gate.json')
    original = {str(previous / OLD_FOLDER / name): manifest['files'][str(OLD_FOLDER / name)]['sha256']
                for name in retained}
    verify_hashes(original)
    ref = previous / OLD_FOLDER / 'reference.json'
    archive_ref = read(ref)
    if digest(ref) != read(previous / OLD_FOLDER / 'preregistration.json')['reference_sha256']:
        raise ValueError('Reference does not match original preregistration')
    if [d['seed'] for d in archive_ref['donors']] != [80, 81, 82, 83, 84]:
        raise ValueError('Unexpected donor seeds')
    ShamReference(tuple(map(tuple, archive_ref['counts'])))
    sources = [*sorted(Path('experiments').glob('social_sham_long*')),
               Path('experiments/social_sham_pressure.py'), Path('tests/test_social_sham_long.py'),
               *(Path(p) for p in read(previous / OLD_FOLDER / 'preregistration.json')['sources'])]
    frozen = {
        'design': design, 'git_commit': head(), 'reference_sha256': digest(ref),
        'created_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
        'archive_files': {**original, str(delivery): digest(delivery)},
        'sources': {str(path): digest(path) for path in sources},
        'schedule_sha256': {}
    }
    root.mkdir(parents=True, exist_ok=False)
    for seed in [*design['seeds'], design['technical']['seed'], design['technical']['archive_seed']]:
        schedule = schedule_for(seed, 'D2')
        frozen['schedule_sha256'][str(seed)] = schedule.checksum()
        save_json(root/'schedules'/f'{seed}.json', {'checksum': schedule.checksum(), **schedule.payload()})
    with (root/'reference.json').open('xb') as stream:
        stream.write(ref.read_bytes())
    save_json(root/'preregistration.json', frozen)


def plan(root):
    frozen = read(root/'preregistration.json')
    verify_hashes({**frozen['sources'], **frozen['archive_files'],
                   str(root/'reference.json'): frozen['reference_sha256']})
    if read(DESIGN) != frozen['design']:
        raise ValueError('Frozen design changed')
    for seed, expected in frozen['schedule_sha256'].items():
        schedule = schedule_for(int(seed), 'D2')
        if expected != schedule.checksum() or read(root/'schedules'/f'{seed}.json') != {
                **json.loads(json.dumps(schedule.payload())), 'checksum': expected}:
            raise ValueError(f'Frozen schedule mismatch for seed {seed}')
    return frozen, ShamReference(tuple(map(tuple, read(root/'reference.json')['counts'])))


@contextmanager
def csv_stream(path, fields):
    with path.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0,
                                               compresslevel=1) as gz:
        with io.TextIOWrapper(gz, encoding='utf8', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            yield writer


def observed_case(root, phase, seed, arm, ticks, frozen, reference):
    folder = root / phase / f'{seed}_{arm}'
    cfg = Config.evolution(brain='learning', random_seed=seed, max_ticks=ticks)
    schedule = schedule_for(seed, 'D2')
    dynamic = DynamicResourceConfig(50)
    start, cpu = perf_counter(), process_time()
    with ExitStack() as stack:
        writer = StudyWriter(stack, folder)
        inputs = stack.enter_context(csv_stream(folder/'inputs.csv.gz', ('sequence', 'used_token')))
        pressure = stack.enter_context(csv_stream(folder/'pressure.csv.gz', PRESSURE_FIELDS))
        observer = PressureObserver(writer, schedule, inputs, pressure)
        sim = Simulation(cfg, **settings('B'), physical_architecture='Q1', resource_ecology=ecology_config('E2'),
                         dynamic_resource=dynamic, resource_observer=observer, social_learning_observer=observer,
                         social_sham=reference if arm == 'B-sham' else None)
        if sim.resource_system.schedule.checksum() != frozen['schedule_sha256'][str(seed)]:
            raise ValueError('Runtime schedule differs from preregistration')
        initial = fingerprints(sim, True)
        checkpoints, actions = {0: fingerprint(sim)}, {0: observer.action_sha.hexdigest()}
        stock = tuple((t.food, t.water) for row in sim.world.tiles for t in row)
        spawns = tuple((h.id, h.x, h.y, h.genome, h.brain.rng.getstate(), h.brain.vocal_rng.getstate())
                       for h in sim.agents)
        matched = sha256(repr((stock, spawns)).encode()).hexdigest()
        while sim.tick < ticks and sim.population:
            sim.step()
            if sim.tick % 100 == 0:
                checkpoints[sim.tick] = fingerprint(sim)
                actions[sim.tick] = observer.action_sha.hexdigest()
                print(phase, seed, arm, 'tick', sim.tick, flush=True)
        checkpoints[sim.tick] = fingerprint(sim)
        actions[sim.tick] = observer.action_sha.hexdigest()
        observer.finish(sim)
        final = state_digest(sim)

    metadata = {
        'version': '0.8.4', 'study_version': frozen['design']['version'], 'completed': True,
        'arm': arm, 'mode': 'B', 'architecture': 'Q1', 'seed': seed, 'ecology': 'D2',
        'tick': sim.tick, 'config': asdict(cfg), 'social_mode': sim.social_learning.mode,
        'schedule_sha256': schedule.checksum(), 'observation_enabled': True,
        'resource_ecology': asdict(sim.resource_ecology), 'dynamic_resource': asdict(dynamic),
        'reference_sha256': frozen['reference_sha256'], 'code_commit': frozen['git_commit'],
        'initial_matched_sha256': matched, 'histogram_edges': EDGES, 'statistics': asdict(sim.statistics),
        'action_sha256': observer.action_sha.hexdigest(),
        'fingerprints': {'initial_ecology': initial, 'checkpoints': checkpoints,
                         'action_checkpoints': actions, 'ecological_final': final},
        'files': {k: {'sha256': digest(path), 'bytes': path.stat().st_size, 'rows': writer.counts[k]}
                  for k, path in writer.paths.items()},
        'inputs_sha256': digest(folder/'inputs.csv.gz'), 'pressure_sha256': digest(folder/'pressure.csv.gz'),
        'preregistration_sha256': digest(root/'preregistration.json'),
        'runtime': {'wall_seconds': perf_counter()-start, 'cpu_seconds': process_time()-cpu, 'peak_bytes': peak()}
    }
    save_json(folder/'metadata.json', metadata)
    return folder/'metadata.json'


def technical(root, v084, test_log):
    from experiments.social_sham_long_analysis import read_pressure

    frozen, reference = plan(root)
    spec = frozen['design']['technical']
    text = test_log.read_text()
    match = re.search(r'^Ran (\d+) tests ', text, re.MULTILINE)
    if not match or int(match[1]) < spec['minimum_previous_tests'] or not text.rstrip().endswith('\nOK'):
        raise ValueError('Complete regression suite must pass without reported skips')
    historic = v084 / 'pilot/D2_Q1_B_45/metadata.json'
    previous = historical_case(root, 'legacy', spec['archive_seed'], 'B', spec['archive_ticks'], frozen,
                               reference, observed=False)
    if any(read(historic)[k] != read(previous)[k] for k in IDENTITY_KEYS):
        raise ValueError('Archived ordinary B changed')
    receipts = [test_log, historic, previous]
    seed, ticks = spec['seed'], spec['ticks']
    for arm in frozen['design']['arms']:
        on = observed_case(root, 'gate-on', seed, arm, ticks, frozen, reference)
        off = historical_case(root, 'gate-off', seed, arm, ticks, frozen, reference, observed=False)
        repeat = observed_case(root, 'gate-repeat', seed, arm, ticks, frozen, reference)
        a, b, c = map(read, (on, off, repeat))
        if any(not a[k] == b[k] == c[k] for k in IDENTITY_KEYS):
            raise ValueError('Recording changed replay, or observers disagree')
        if any(a[k] != c[k] for k in ('files', 'inputs_sha256', 'pressure_sha256')):
            raise ValueError('Repeated streams differ')
        _, _, frame = audit_case(on, root, ticks)
        read_pressure(on.parent, a, frame)
        receipts.extend((on, off, repeat))
    save_json(root/'technical_gate.json', {'passed': True, 'tests': int(match[1]),
        'verified': ['historical_ordinary_B', 'observer_on_off_repeat', 'stream_hashes', 'resource_and_pressure_balance'],
        'preregistration_sha256': digest(root/'preregistration.json'),
        'inputs': {str(path): digest(path) for path in receipts}})


def validate(root, seed):
    frozen, reference = plan(root)
    receipt = read(root/'technical_gate.json')
    if not receipt['passed'] or receipt['preregistration_sha256'] != digest(root/'preregistration.json'):
        raise ValueError('Technical gate incomplete')
    verify_hashes(receipt['inputs'])
    design = frozen['design']
    if seed not in design['seeds']:
        raise ValueError('Unregistered seed')
    if any((root/'validity'/f'{seed}_{arm}').exists() for arm in design['arms']):
        raise ValueError('Refusing to overwrite an existing validation recording')
    for arm in design['arms']:
        observed_case(root, 'validity', seed, arm, design['ticks'], frozen, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--previous', type=Path, required=True)
    gate = commands.add_parser('technical')
    gate.add_argument('--v084', type=Path, required=True)
    gate.add_argument('--test-log', type=Path, required=True)
    cases = commands.add_parser('validate')
    cases.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.root, args.previous)
    elif args.command == 'technical':
        technical(args.root, args.v084, args.test_log)
    else:
        validate(args.root, args.seed)


if __name__ == '__main__':
    main()
