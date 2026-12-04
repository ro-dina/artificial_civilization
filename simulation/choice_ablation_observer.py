"""Compare exploitation choices at the same decision without advancing live RNG."""
from collections import Counter
from random import Random

from agents.shared_learning import ChoiceAblatedBrain
from simulation.shared_learning_observer import SharedLearningObserver, greedy


def matched_choices(rng, combined, base):
    """Choose from both tie sets using identical starting random states."""
    state = rng.getstate()
    clone = Random(0)
    clone.setstate(state)
    combined_choice = clone.choice(combined)
    clone.setstate(state)
    return combined_choice, clone.choice(base)


class ChoiceAblationObserver(SharedLearningObserver):
    def __init__(self, sink, mode, schedule, *, probe=True):
        super().__init__(sink, 'Q1', mode, schedule)
        self.probe_enabled = probe and mode == 'B'
        self.choice_counts = Counter()
        self.differing_ties = False
        self.combined_choice = self.base_choice = None

    def before_greedy(self, state, values):
        self.combined_choice = self.base_choice = None
        if not self.probe_enabled:
            return
        base, _ = self.brain.components(state)
        combined_ties = greedy(values)
        base_ties = greedy(self.brain._values[base])
        self.differing_ties = combined_ties != base_ties
        if self.differing_ties:
            self.combined_choice, self.base_choice = matched_choices(
                self.brain.rng, combined_ties, base_ties)

    def selected(self, brain, state, values, index):
        super().selected(brain, state, values, index)
        if not self.probe_enabled:
            return
        self.choice_counts['decisions'] += 1
        if brain.last_exploratory:
            # The exploratory action is identical at this decision in both selectors.
            self.choice_counts['exploration'] += 1
            base, _ = brain.components(state)
            self.choice_counts['tie_set_changed'] += greedy(values) != greedy(brain._values[base])
        else:
            self.choice_counts['exploitation'] += 1
            self.choice_counts['tie_set_changed'] += self.differing_ties
            if self.differing_ties:
                expected = self.base_choice if isinstance(brain, ChoiceAblatedBrain) else self.combined_choice
                if index != expected:
                    raise ValueError('Matched probe disagrees with realized choice')
                self.choice_counts['matched_choice_changed'] += self.combined_choice != self.base_choice
