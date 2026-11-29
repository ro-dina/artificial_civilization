"""Passive component accounting and compact actual-decision records for v0.8.4."""
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, fields
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
import csv
import gzip
import io
import json

from agents.shared_learning import BASE, RESIDUAL, SharedLearningBrain
from agents.social_learning import extract
from simulation.controls_observer import C_INDEX
from simulation.social_learning_observer import policy
from simulation.statistics import Statistics

EDGES = (-1, -.5, -.25, -.1, -.05, -.02, -.01, -.001, 0, .001, .01, .02, .05, .1, .25, .5, 1)
COUNTS = (
    'decisions', 'first_x', 'first_full', 'recreated_full', 'updated_prediction', 'exact_full_reuse',
    'base_reuse', 'residual_reuse', 'cross_suffix_reuse', 'first_full_transfer', 'first_full_trained_base',
    'nonzero_residual', 'greedy_set_changed', 'chosen_outside_base_greedy', 'exploit_outside_base_greedy',
    'exploratory', 'updates', 'terminal_updates', 'full_allocations', 'base_allocations', 'residual_allocations',
    'full_evictions', 'base_evictions', 'residual_evictions', 'td_abs_sum', 'q_change_abs_sum',
    'residual_linf_sum', 'residual_policy_tv_sum', 'signals', 'identified', 'masked', 'silence',
    *(f'action_{i}' for i in range(8)),
)
OCCUPANCY = ('full', 'base', 'residual')
SCHEMAS = {
    'ticks': (*(f.name for f in fields(Statistics)), *COUNTS,
              *(f'{component}_{metric}' for component in OCCUPANCY for metric in ('rows', 'retained_updates')),
              'max_physical_rows', 'vocal_rows', 'food_stock', 'water_stock', 'schedule_epoch',
              *(f'{resource}_{metric}' for resource in ('food', 'water') for metric in ('eligible', 'attempted', 'realized', 'rejected'))),
    'decisions': ('sequence', 'tick', 'agent_id', 'own_index', 'birth_tick', 'age', 'base_id', 'b_token',
                  'c_token', 'action', 'x', 'y', 'post_x', 'post_y', 'water_here', 'water_consumed',
                  'food_consumed', 'reward', 'terminal'),
    'states': ('base_id', 'key_json'),
    'individuals': ('agent_id', 'founder', 'birth_tick', 'duration', 'censored', 'death_cause',
                    'opportunities', 'water', 'food', 'drink_attempts'),
    'histograms': ('metric', 'bin', 'count'),
    'probes': ('tick', 'kind', 'minimum_visits', 'pairs', 'agents', 'greedy_set_changes',
               'ranking_changes', 'policy_tv_sum', 'residual_difference_sum'),
}


class StudyWriter:
    def __init__(self, stack, folder):
        self.paths = {kind: Path(folder) / (kind + '.csv.gz') for kind in SCHEMAS}
        self.writers = {}
        self.counts = Counter()
        Path(folder).mkdir(parents=True, exist_ok=False)
        for kind, path in self.paths.items():
            raw = stack.enter_context(path.open('xb'))
            compressed = stack.enter_context(gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=1))
            stream = stack.enter_context(io.TextIOWrapper(compressed, encoding='utf8', newline=''))
            writer = self.writers[kind] = csv.DictWriter(stream, fieldnames=SCHEMAS[kind])
            writer.writeheader()

    def __call__(self, kind, row):
        self.writers[kind].writerow(row)
        self.counts[kind] += 1


def greedy(values):
    best = max(values)
    return tuple(i for i, value in enumerate(values) if value == best)


def ranking(values):
    return tuple(tuple(i for i, value in enumerate(values) if value == level)
                 for level in sorted(set(values), reverse=True))


class Experience:
    def __init__(self, human):
        self.founder = int(human.parent_a_id is None)
        self.birth = human.birth_tick
        self.opportunities = self.water = self.food = self.attempts = 0
        self.x_seen = set()
        self.full_seen = set()
        self.rows = {}  # key -> [visits, updates, first updating suffix, multiple suffixes]
        self.occupancy = Counter()


class SharedLearningObserver:
    supports_shared_physical = True

    def __init__(self, sink, architecture, mode, schedule):
        self.sink = sink
        self.shared = architecture == 'Q1'
        self.suffix = {'A': 0, 'B': 1, 'C': 2}[mode]
        self.schedule = schedule
        self.histories = {}
        self.catalog = {}
        self.total = Counter()
        self.current = Counter()
        self.histogram = Counter()
        self.action_sha = sha256()
        self.supply = {}
        self.last_probe = 0
        self.finished = False

    def bind(self, sim):
        self.sim = sim

    def before_regeneration(self, sim):
        self.current.clear()

    def after_regeneration(self, sim, food, water):
        self.supply = sim.resource_system.last_supply.copy()
        for resource, count in (('food', food), ('water', water)):
            if self.supply[resource + '_realized'] != count or self.supply[resource + '_attempted'] - count != self.supply[resource + '_rejected']:
                raise ValueError('Supply accounting mismatch')

    def _add(self, key, amount=1):
        self.current[key] += amount
        self.total[key] += amount

    def begin(self, human, observation, tick):
        self.human = human
        self.tick = tick
        self.brain = human.brain
        history = self.histories.get(human.id)
        if history is None:
            history = self.histories[human.id] = Experience(human)
        self.history = history
        self.brain._physical_observer = self
        self.start = human.x, human.y
        self.water_here = self.sim.world.tile_at(*self.start).water
        self.features = extract(getattr(observation, 'individuals', ()), getattr(human, 'social_memory', None),
                                include_memory=True)
        self._add(observation.auditory.kind.value.lower())

    def split(self, state):
        if not self.suffix:
            return state, ()
        return state[:-self.suffix], state[-self.suffix:]

    def start_state(self, state, present):
        x, _ = self.split(state)
        self.novel = state not in self.history.full_seen
        self._add('first_full', int(self.novel))
        self._add('first_x', int(x not in self.history.x_seen))
        full_key = (RESIDUAL, state) if self.shared and self.suffix else (BASE, state) if self.shared else state
        self._add('recreated_full', int(not self.novel and full_key not in self.history.rows))
        self.history.x_seen.add(x)
        self.history.full_seen.add(state)

    def _label(self, key):
        return ('base' if key[0] == BASE else 'residual') if self.shared else 'full'

    def allocated(self, key):
        self.history.rows[key] = [0, 0, None, False]
        label = self._label(key)
        self.history.occupancy[label + '_rows'] += 1
        self._add(label + '_allocations')

    def evicted(self, key):
        _, updates, _, _ = self.history.rows.pop(key)
        label = self._label(key)
        self.history.occupancy[label + '_rows'] -= 1
        self.history.occupancy[label + '_retained_updates'] -= updates
        self._add(label + '_evictions')

    def physical_td(self, error):
        if not isfinite(error):
            raise ValueError('Nonfinite physical TD error')
        self.histogram['td_error', bisect_right(EDGES, error)] += 1
        self._add('td_abs_sum', abs(error))

    def updated(self, state, index, old, new, terminal):
        if not isfinite(new):
            raise ValueError('Nonfinite physical Q value')
        self._add('updates')
        self._add('terminal_updates', int(terminal))
        self._add('q_change_abs_sum', abs(new - old))
        if self.shared:
            base, residual = self.brain.components(state)
            _, suffix = self.split(state)
            row = self.history.rows[base]
            if row[1] == 0:
                row[2] = suffix
            elif row[2] != suffix:
                row[3] = True
            row[1] += 1
            self.history.occupancy['base_retained_updates'] += 1
            if residual is not None:
                self.history.rows[residual][1] += 1
                self.history.occupancy['residual_retained_updates'] += 1
        else:
            self.history.rows[state][1] += 1
            self.history.occupancy['full_retained_updates'] += 1

    def selected(self, brain, state, values, index):
        self._add('decisions')
        self._add(f'action_{index}')
        self._add('exploratory', int(brain.last_exploratory))
        rows = self.history.rows
        if self.shared:
            base_key, residual_key = brain.components(state)
            rows[base_key][0] += 1
            _, suffix = self.split(state)
            base_row = rows[base_key]
            trained = base_row[1] > 0
            self._add('base_reuse', int(trained))
            self._add('first_full_trained_base', int(trained and self.novel))
            if residual_key is not None:
                rows[residual_key][0] += 1
                seen_residual = rows[residual_key][1] > 0
                base, residual = brain._values[base_key], brain._values[residual_key]
                magnitude = max(map(abs, residual))
                cross_suffix = trained and (base_row[3] or base_row[2] != suffix) and any(base)
                self._add('cross_suffix_reuse', int(cross_suffix))
                self._add('first_full_transfer', int(cross_suffix and self.novel))
                self._add('nonzero_residual', int(magnitude != 0))
                self._add('residual_linf_sum', magnitude)
                self._add('residual_reuse', int(seen_residual))
                self._add('updated_prediction', int(trained or seen_residual))
                self._add('exact_full_reuse', int(seen_residual))
                base_greedy = greedy(base)
                outside = index not in base_greedy
                self._add('chosen_outside_base_greedy', int(outside))
                self._add('exploit_outside_base_greedy', int(outside and not brain.last_exploratory))
                if magnitude:
                    combined_greedy = greedy(values)
                    changed = base_greedy != combined_greedy
                    self._add('greedy_set_changed', int(changed))
                    if changed:
                        overlap = len(set(base_greedy).intersection(combined_greedy))
                        tv = (1 - brain.epsilon) * (1 - overlap / max(len(base_greedy), len(combined_greedy)))
                        self._add('residual_policy_tv_sum', tv)
            else:
                self._add('updated_prediction', int(trained))
                self._add('exact_full_reuse', int(trained))
        else:
            rows[state][0] += 1
            trained = rows[state][1] > 0
            self._add('updated_prediction', int(trained))
            self._add('exact_full_reuse', int(trained))

        x, _ = self.split(state)
        if x not in self.catalog:
            self.catalog[x] = len(self.catalog)
            self.sink('states', {'base_id': self.catalog[x], 'key_json': json.dumps(x, separators=(',', ':'))})
        self.action_index = index
        self.base_id = self.catalog[x]

    def resource_outcome(self, human, decision, cause, food, water, success):
        h = self.history
        drink = int(decision.action.value == 'drink')
        if water != int(drink and self.water_here > 0):
            raise ValueError('Actual drinking record disagrees with origin')
        reward = human.brain.last_reward
        if not isfinite(reward):
            raise ValueError('Nonfinite observed reward')
        self.sink('decisions', {'sequence': self.total['decisions'] - 1, 'tick': self.tick, 'agent_id': human.id,
            'own_index': h.opportunities, 'birth_tick': h.birth, 'age': human.age - 1,
            'base_id': self.base_id, 'b_token': self.features.visible, 'c_token': C_INDEX[self.features.suffix],
            'action': self.action_index, 'x': self.start[0], 'y': self.start[1], 'post_x': human.x, 'post_y': human.y,
            'water_here': self.water_here, 'water_consumed': water, 'food_consumed': food,
            'reward': reward, 'terminal': int(cause is not None)})
        h.opportunities += 1
        h.water += water
        h.food += food
        h.attempts += drink
        self.histogram['reward', bisect_right(EDGES, reward)] += 1

    def outcome(self, human, decision, cause):
        self._add('signals', int(decision.signal_id is not None))
        self.histogram['vocal_choice', 0 if decision.signal_id is None else decision.signal_id + 1] += 1
        self.action_sha.update(json.dumps((self.tick, human.id, *self.start, decision.action.value, decision.signal_id,
            human.x, human.y, human.age, human.hunger, human.thirst, human.energy, human.alive),
            separators=(',', ':')).encode())
        del human.brain._physical_observer
        if cause is not None:
            self._close(human, cause)
        self.human = self.brain = self.history = None

    def _close(self, human, cause):
        h = self.histories.pop(human.id, None)
        if h is None:
            h = Experience(human)
        self.sink('individuals', {'agent_id': human.id, 'founder': h.founder, 'birth_tick': h.birth,
            'duration': human.age, 'censored': int(cause is None), 'death_cause': cause,
            'opportunities': h.opportunities, 'water': h.water, 'food': h.food, 'drink_attempts': h.attempts})
        self.histogram['life_unique_x', len(h.x_seen)] += 1
        self.histogram['life_unique_full', len(h.full_seen)] += 1

    def tick_end(self, sim):
        stats = sim.statistics
        counts = Counter()
        max_rows = 0
        for human in sim.agents:
            brain = human.brain
            if isinstance(brain, SharedLearningBrain) != self.shared:
                raise ValueError('Wrong physical architecture')
            max_rows = max(max_rows, brain.memory_size)
            history = self.histories.get(human.id)
            if brain.memory_size > brain.capacity or brain.capacity > 256:
                raise ValueError('Physical row budget exceeded')
            if history is not None:
                if len(history.rows) != brain.memory_size:
                    raise ValueError('Physical row residency disagrees with diagnostics')
                counts.update(history.occupancy)
            pending = brain._pending
            if human.age > 0 and (pending is None or pending.reward is None):
                raise ValueError('Surviving actor must have a completed pending transition')
            if human.age == 0 and pending is not None:
                raise ValueError('Newborn cannot have a pending transition')
            counts['vocal_rows'] += brain.vocal_memory_size
        stock = {}
        for resource in ('food', 'water'):
            values = [getattr(tile, resource) for row in sim.world.tiles for tile in row]
            actual = sum(values)
            expected = (getattr(sim.config, 'initial_' + resource) + getattr(stats, resource + '_regenerated')
                        - getattr(stats, resource + '_consumed'))
            if actual != expected or not 0 <= min(values) <= max(values) <= getattr(sim.config, resource + '_capacity'):
                raise ValueError('Resource mass balance or capacity failed')
            stock[resource + '_stock'] = actual
        self.sink('ticks', {**asdict(stats), **{k: self.current[k] for k in COUNTS},
            **{f'{label}_{metric}': counts[f'{label}_{metric}'] for label in OCCUPANCY for metric in ('rows', 'retained_updates')},
            'max_physical_rows': max_rows, 'vocal_rows': counts['vocal_rows'], **stock,
            'schedule_epoch': self.schedule.epoch(sim.tick),
            **{k: self.supply.get(k, 0) for k in SCHEMAS['ticks'] if k.endswith(('_eligible', '_attempted', '_realized', '_rejected'))}})
        if sim.tick and sim.tick % 100 == 0:
            self.probes(sim)

    def probes(self, sim):
        if not self.suffix:
            return
        for minimum in (2, 5):
            for kind in ('all_social', 'memory_only') if self.suffix == 2 else ('all_social',):
                counts = Counter()
                for human in sim.agents:
                    history = self.histories.get(human.id)
                    if history is None:
                        continue
                    brain = human.brain
                    groups = defaultdict(list)
                    for key, (visits, updates, _, _) in history.rows.items():
                        if visits < minimum or updates < 1 or self.shared and key[0] != RESIDUAL:
                            continue
                        state = key[1] if self.shared else key
                        if self.shared and brain.components(state)[0] not in brain._values:
                            continue
                        prediction = brain._prediction(state)
                        residual = brain._values[key] if self.shared else None
                        suffix_length = 1 if kind == 'memory_only' else self.suffix
                        groups[state[:-suffix_length]].append((prediction, residual))
                    before = counts['pairs']
                    for entries in groups.values():
                        for (left, lr), (right, rr) in combinations(entries, 2):
                            counts['pairs'] += 1
                            counts['greedy_set_changes'] += greedy(left) != greedy(right)
                            counts['ranking_changes'] += ranking(left) != ranking(right)
                            counts['policy_tv_sum'] += sum(abs(a-b) for a, b in zip(policy(left, brain.epsilon), policy(right, brain.epsilon))) / 2
                            if self.shared:
                                counts['residual_difference_sum'] += max(abs(a-b) for a, b in zip(lr, rr))
                    counts['agents'] += counts['pairs'] > before
                self.sink('probes', {'tick': sim.tick, 'kind': kind, 'minimum_visits': minimum,
                    **{k: counts[k] for k in SCHEMAS['probes'][3:]}})
        self.last_probe = sim.tick

    def finish(self, sim):
        if self.finished:
            raise ValueError('Observer already closed')
        if sim.tick != self.last_probe:
            self.probes(sim)
        for human in sim.agents:
            self._close(human, None)
        for (metric, bucket), count in sorted(self.histogram.items()):
            self.sink('histograms', {'metric': metric, 'bin': bucket, 'count': count})
        self.finished = True
        self.sim = None
