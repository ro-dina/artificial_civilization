"""Physical Q with a shared X estimate and optional social residual."""
from agents.learning import LearningBrain
from agents.social_learning import SocialLearningBrain

BASE, RESIDUAL = 0, 1
SUFFIX_SIZE = {'none': 0, 'perception': 1, 'memory': 2}
BASE_FRACTION = 0.5


class SharedLearningBrain(SocialLearningBrain):
    """One row budget and LRU order across both independent components."""

    def __init__(self, rng, config, mode='none'):
        if mode not in SUFFIX_SIZE:
            raise ValueError('Expected an existing social learning mode')
        minimum = 1 if mode == 'none' else 2
        if not minimum <= config.learning_memory_capacity <= 256:
            raise ValueError(f'Q1 in {mode} mode requires {minimum} to 256 physical rows')
        LearningBrain.__init__(self, rng, config)
        self.social_mode = mode

    def physical_state(self, body, observation, original=None):
        if self.social_mode == 'none':
            return LearningBrain.physical_state(self, body, observation, original)
        return super().physical_state(body, observation, original)

    def components(self, state):
        suffix = SUFFIX_SIZE[self.social_mode]
        if not suffix:
            return (BASE, state), None
        return (BASE, state[:-suffix]), (RESIDUAL, state)

    def _prediction(self, state):
        base_key, residual_key = self.components(state)
        base = self._values.get(base_key)
        residual = self._values.get(residual_key)
        if base is None:
            return residual
        if residual is None:
            return base
        return [b + r for b, r in zip(base, residual)]

    def inspect_physical_q(self, state):
        estimate = self._prediction(state)
        return estimate is not None, tuple(estimate) if estimate is not None else (0.0,) * len(self.actions)

    def _touch(self, key, observer):
        if key not in self._values:
            if len(self._values) == self.capacity:
                evicted, _ = self._values.popitem(last=False)
                if observer is not None:
                    observer.evicted(evicted)
            self._values[key] = [0.0] * len(self.actions)
            if observer is not None:
                observer.allocated(key)
        self._values.move_to_end(key)
        return self._values[key]

    def _rows(self, state, observer):
        base_key, residual_key = self.components(state)
        base = self._touch(base_key, observer)
        residual = self._touch(residual_key, observer) if residual_key is not None else None
        return base, residual

    def _remember(self, state):
        base, residual = self._rows(state, getattr(self, '_physical_observer', None))
        return base if residual is None else [b + r for b, r in zip(base, residual)]

    def _update(self, next_value, terminal=False):
        transition = self._pending
        if transition is None or transition.reward is None:
            raise RuntimeError('Learning requires a completed action outcome')
        observer = getattr(self, '_physical_observer', None)
        base, residual = self._rows(transition.state, observer)
        index = transition.action_index
        old_value = base[index] if residual is None else base[index] + residual[index]
        target = transition.reward if terminal else transition.reward + self.discount * next_value
        error = target - old_value
        correction = self.learning_rate * error
        if residual is None:
            base[index] += correction
            new_value = base[index]
        else:
            base[index] += BASE_FRACTION * correction
            residual[index] += (1 - BASE_FRACTION) * correction
            new_value = base[index] + residual[index]
        self.learning_updates += 1
        if observer is not None:
            observer.physical_td(error)
            observer.updated(transition.state, index, old_value, new_value, terminal)
        self._pending = None


class ChoiceAblatedBrain(SharedLearningBrain):
    """Keep both Q1 components except when ranking actions for exploitation."""

    def _greedy_values(self, state, values):
        base_key, _ = self.components(state)
        return self._values[base_key]
