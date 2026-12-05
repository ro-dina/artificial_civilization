"""A presence-matched surrogate for the original whole Q1/B token."""
from dataclasses import dataclass, replace
from random import Random

from agents.shared_learning import SharedLearningBrain
from agents.social_learning import SocialFeatures, SocialLearningObservation


@dataclass(frozen=True, slots=True)
class ShamReference:
    """Counts for tokens 1–10: episode start, then ten previous-positive rows."""
    counts: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if type(self.counts) is not tuple or len(self.counts) != 11 or any(
            type(row) is not tuple or len(row) != 10
            or any(type(n) is not int or n < 0 for n in row) or not sum(row)
            for row in self.counts
        ):
            raise ValueError('Expected eleven supported rows of ten nonnegative token counts')

    def sample(self, previous, rng):
        weights = self.counts[previous]
        ticket = rng.randrange(sum(weights))
        for token, weight in enumerate(weights, 1):
            if ticket < weight:
                return token
            ticket -= weight
        raise RuntimeError('Invalid sham token counts')


class ShamLearningBrain(SharedLearningBrain):
    """Feed one surrogate observation to the existing selection and update path."""

    def __init__(self, rng, config, reference, stream_id):
        super().__init__(rng, config, 'perception')
        self.sham_rng = Random(f'{config.random_seed}:v086:social-sham:{stream_id}')
        self.sham_reference = reference
        self.sham_last = 0

    def choose_action(self, human, observation):
        if not isinstance(observation, SocialLearningObservation) or observation.social.remembered_direction is not None:
            raise ValueError('Sham requires the existing B observation')
        if self._pending is not None and self._pending.reward is None:
            raise RuntimeError('Learning requires a completed action outcome')
        self.sham_last = (
            self.sham_reference.sample(self.sham_last, self.sham_rng)
            if observation.social.visible else 0
        )
        return super().choose_action(human, replace(observation, social=SocialFeatures(self.sham_last)))
