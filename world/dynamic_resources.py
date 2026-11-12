"""Opt-in v083 exogenous productivity schedule; existing resource units stay put."""
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json
from random import Random

from world.resource_ecology import PatchGeometry, ResourceEcology, spatial_weights


@dataclass(frozen=True, slots=True)
class DynamicResourceConfig:
    """Separate experiment configuration; None interval delegates to static E2."""
    interval: int | None = None
    step_cells: int = 2
    horizon: int = 500

    def __post_init__(self):
        if self.interval is not None and (type(self.interval) is not int or self.interval < 1):
            raise ValueError('interval must be None or a positive integer')
        for name in ('step_cells', 'horizon'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(name + ' must be a positive integer')


@dataclass(frozen=True, slots=True)
class PatchSchedule:
    """Immutable centers only, never given an agent, resource grid or RNG state."""
    width: int
    height: int
    radius: int
    interval: int | None
    horizon: int
    step_cells: int
    seed: str
    ticks: tuple[int, ...]
    centers: tuple[tuple[tuple[int, int], ...], ...]

    @classmethod
    def generate(cls, config, ecology, dynamic):
        if not isinstance(dynamic, DynamicResourceConfig):
            raise ValueError('DynamicResourceConfig required')
        geometry = PatchGeometry.generate(config, ecology)
        seed = f'{config.random_seed}:resources:dynamic_schedule:v083'
        rng = Random(seed)
        ticks = (0,) if dynamic.interval is None else (0, *range(dynamic.interval, dynamic.horizon + 1, dynamic.interval))
        epochs = [geometry.centers]
        directions = ((0, -1), (0, 1), (1, 0), (-1, 0))
        for _ in ticks[1:]:
            following = []
            for x, y in epochs[-1]:
                dx, dy = directions[rng.randrange(len(directions))]
                following.append((_reflect(x + dx * dynamic.step_cells, config.world_width),
                                  _reflect(y + dy * dynamic.step_cells, config.world_height)))
            epochs.append(tuple(following))
        return cls(config.world_width, config.world_height, ecology.patch_radius, dynamic.interval,
                   dynamic.horizon, dynamic.step_cells, seed, tuple(ticks), tuple(epochs))

    def epoch(self, tick):
        if type(tick) is not int or not 0 <= tick <= self.horizon:
            raise ValueError('Tick outside frozen patch schedule')
        return bisect_right(self.ticks, tick) - 1

    def geometry(self, tick, *, former=False):
        index = self.epoch(tick) - int(former)
        if index < 0:
            return None
        centers = self.centers[index]
        mask = tuple(any(max(abs(x - cx), abs(y - cy)) <= self.radius for cx, cy in centers)
                     for y in range(self.height) for x in range(self.width))
        return PatchGeometry(centers, self.radius, mask, self.seed)

    def payload(self):
        return {'version': '0.8.3', 'width': self.width, 'height': self.height, 'radius': self.radius,
                'interval': self.interval, 'horizon': self.horizon, 'step_cells': self.step_cells,
                'seed': self.seed, 'ticks': self.ticks, 'centers': self.centers,
                'timing': 'New centers apply BEFORE regeneration at each listed positive tick; existing units never move.',
                'geometry': 'Cardinal step with reflection at cell-center bounds. Patches may overlap. Shared food/water centers.'}

    def checksum(self):
        return sha256(json.dumps(self.payload(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _reflect(coordinate, size):
    if size == 1:
        return 0
    value = coordinate % (2 * (size - 1))
    return min(value, 2 * (size - 1) - value)


class DynamicResourceEcology(ResourceEcology):
    """Only the weights change; inherited supply/placement algorithms are untouched."""
    def __init__(self, config, ecology, dynamic):
        if not isinstance(dynamic, DynamicResourceConfig) or dynamic.interval is None:
            raise ValueError('An enabled dynamic interval is required')
        if not ecology.localization_strength:
            raise ValueError('Dynamic patches require existing positive localization')
        super().__init__(config, ecology)
        self.schedule = PatchSchedule.generate(config, ecology, dynamic)
        self.tick = 0

    def prepare_tick(self, tick):
        """Change future productivity only. No World or agents are accepted here."""
        if tick != self.tick + 1:
            raise ValueError('Dynamic regeneration ticks must be consecutive')
        index = self.schedule.epoch(tick)
        if index != self.schedule.epoch(self.tick):
            self.geometry = self.schedule.geometry(tick)
            self.weights = spatial_weights(self.geometry, self.ecology.localization_strength)
        self.tick = tick

    def regenerate(self, world, food_rng, water_rng):
        self.prepare_tick(self.tick + 1)
        return super().regenerate(world, food_rng, water_rng)
