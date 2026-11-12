"""Passive v083 extension: supply destinations and per-tick transition diagnostics."""
from collections import Counter
import csv
import gzip
import io
import json

from simulation.resource_observer import ResourceObserver, ResourceWriter, SCHEMAS as OLD, paths as old_paths
from simulation.social_learning_observer import probe
from world.resource_ecology import spatial_weights

COUNTS = ('decisions', 'first_agent_states', 'allocations', 'evictions', 'updates', 'occupancy_sum',
          'moves', 'move_attempts', 'blocked_moves', 'exploratory', 'exploitative',
          'identified', 'masked', 'silence', 'signals_emitted')
ZONES = ('current_only', 'former_only', 'shared', 'neither')
SCHEMAS = {**OLD,
    'dynamic_ticks': ('tick', 'epoch', 'transition', 'former_available', 'centers_json', 'former_centers_json',
        'weight_tv_change', 'current_patch_cells', 'former_patch_cells', *COUNTS, 'vocal_counts_json',
        *(r + '_' + kind + '_' + z for r in ('food', 'water') for kind in ('supply', 'stock') for z in ZONES)),
    'memory_probes': OLD['probes']}


def paths(path):
    files = old_paths(path)
    for kind in ('dynamic_ticks', 'memory_probes'):
        files[kind] = files['ticks'].with_name(files['ticks'].name.replace('.csv.gz', '.' + kind + '.csv.gz'))
    return files


def open_writer(stack, path):
    outputs = paths(path)
    if any(p.exists() for p in outputs.values()):
        raise ValueError('Refusing dynamic diagnostic overwrite')
    writer = ResourceWriter.open(stack, path)
    for kind in ('dynamic_ticks', 'memory_probes'):
        raw = stack.enter_context(outputs[kind].open('xb'))
        compressed = stack.enter_context(gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0, compresslevel=1))
        stream = stack.enter_context(io.TextIOWrapper(compressed, encoding='utf8', newline=''))
        writer.writers[kind] = csv.DictWriter(stream, fieldnames=SCHEMAS[kind])
        writer.writers[kind].writeheader()
    return writer


class DynamicResourceObserver(ResourceObserver):
    def __init__(self, sink, mode, condition, schedule, dense=None):
        super().__init__(sink, mode, condition, schedule.geometry(0))
        self.schedule = schedule
        self.dense = dense
        self.current_epoch = -1
        self.former = None
        self.dynamic_supply = Counter()
        self.tick_start_totals = Counter()
        self.dynamic_vocal = Counter()
        self.weight_tv = 0.

    def _geometry(self, tick):
        epoch = self.schedule.epoch(tick)
        if epoch != self.current_epoch:
            old = self.geometry
            self.geometry = self.schedule.geometry(tick)
            self.former = self.schedule.geometry(tick, former=True)
            self.current_epoch = epoch
            strength = self.sim.resource_ecology.localization_strength
            a, b = spatial_weights(old, strength), spatial_weights(self.geometry, strength)
            self.weight_tv = sum(abs(x - y) for x, y in zip(a, b)) / 2

    def before_regeneration(self, sim):
        self.weight_tv = 0.
        self._geometry(sim.tick)
        self.before_supply = tuple((t.food, t.water) for row in sim.world.tiles for t in row)
        self.tick_start_totals = self.total.copy()
        self.dynamic_vocal.clear()
        self.dynamic_supply.clear()
        super().before_regeneration(sim)

    def zone(self, index):
        current = self.geometry.mask[index]
        former = self.former is not None and self.former.mask[index]
        return 'shared' if current and former else 'current_only' if current else 'former_only' if former else 'neither'

    def after_regeneration(self, sim, food, water):
        super().after_regeneration(sim, food, water)
        for index, tile in enumerate(t for row in sim.world.tiles for t in row):
            for j, resource in enumerate(('food', 'water')):
                gain = getattr(tile, resource) - self.before_supply[index][j]
                if gain < 0:
                    raise RuntimeError('Resources disappeared during regeneration')
                self.dynamic_supply[resource + '_supply_' + self.zone(index)] += gain
        for resource, gain in (('food', food), ('water', water)):
            if sum(self.dynamic_supply[resource + '_supply_' + z] for z in ZONES) != gain:
                raise RuntimeError('Supply destination accounting failed')
        del self.before_supply

    def outcome(self, human, decision, cause):
        self.dynamic_vocal[0 if decision.signal_id is None else decision.signal_id + 1] += 1
        super().outcome(human, decision, cause)

    def probes(self, sim):
        super().probes(sim)
        if self.condition == 'C':
            agents = [(h, self.agents.get(h.id, {})) for h in sorted(sim.agents, key=lambda h: h.id)]
            for minimum in (2, 5):
                self.sink('memory_probes', probe(agents, 'memory', sim.tick, minimum, 'memory_only'))

    def tick_end(self, sim):
        self._geometry(sim.tick)
        super().tick_end(sim)
        if self.dense is not None:
            self.dense.snapshot(sim)
        row = {'tick': sim.tick, 'epoch': self.current_epoch,
               'transition': int(sim.tick in self.schedule.ticks[1:]), 'former_available': int(self.former is not None),
               'centers_json': json.dumps(self.geometry.centers, separators=(',', ':')),
               'former_centers_json': json.dumps(self.former.centers, separators=(',', ':')) if self.former else '',
               'weight_tv_change': self.weight_tv, 'current_patch_cells': sum(self.geometry.mask),
               'former_patch_cells': sum(self.former.mask) if self.former else None,
               **{name: self.total[name] - self.tick_start_totals[name] for name in COUNTS},
               'vocal_counts_json': json.dumps([self.dynamic_vocal[i] for i in range(sim.config.signal_vocab_size + 1)], separators=(',', ':'))}
        for resource in ('food', 'water'):
            for z in ZONES:
                row[resource + '_supply_' + z] = self.dynamic_supply[resource + '_supply_' + z]
                row[resource + '_stock_' + z] = 0
            for index, tile in enumerate(t for r in sim.world.tiles for t in r):
                row[resource + '_stock_' + self.zone(index)] += getattr(tile, resource)
        self.sink('dynamic_ticks', row)
