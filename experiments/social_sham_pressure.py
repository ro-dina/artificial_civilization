"""Passive capacity diagnostics for the unchanged Q1 sham."""
from agents.shared_learning import BASE, RESIDUAL
from simulation.social_sham_observer import ShamObserver

COMPONENTS = ('base', 'residual')
STAGES = ('pre', 'choice', 'end')
PRESSURE_FIELDS = (
    'sequence',
    *(f'{stage}_{component}_rows' for stage in STAGES for component in COMPONENTS),
    *(f'{component}_{kind}' for kind in ('allocations', 'opportunities', 'evictions') for component in COMPONENTS),
)


class PressureObserver(ShamObserver):
    def __init__(self, sink, schedule, input_writer, pressure_writer):
        super().__init__(sink, schedule, input_writer)
        self.pressure_writer = pressure_writer

    def residency(self):
        return tuple(self.history.occupancy[f'{component}_rows'] for component in COMPONENTS)

    def begin(self, human, observation, tick):
        super().begin(human, observation, tick)
        self.pre = self.residency()
        self.allocations = [0, 0]
        self.opportunities = [0, 0]
        self.evictions = [0, 0]
        self.awaiting_replacement = False

    def evicted(self, key):
        if self.awaiting_replacement or key[0] not in (BASE, RESIDUAL):
            raise ValueError('Unexpected eviction callback')
        self.evictions[key[0]] += 1
        self.awaiting_replacement = True
        super().evicted(key)

    def allocated(self, key):
        if key[0] not in (BASE, RESIDUAL):
            raise ValueError('Unexpected allocation callback')
        self.allocations[key[0]] += 1
        self.opportunities[key[0]] += self.awaiting_replacement
        self.awaiting_replacement = False
        super().allocated(key)

    def selected(self, brain, state, values, index):
        super().selected(brain, state, values, index)
        self.choice = self.residency()

    def resource_outcome(self, human, decision, cause, food, water, success):
        super().resource_outcome(human, decision, cause, food, water, success)
        if self.awaiting_replacement:
            raise ValueError('Eviction had no replacement')
        self.pressure_writer.writerow((self.total['decisions'] - 1, *self.pre, *self.choice,
                                       *self.residency(), *self.allocations, *self.opportunities,
                                       *self.evictions))
