"""Record the true B token and the token actually used by Physical Q."""
from simulation.shared_learning_observer import SharedLearningObserver


class ShamObserver(SharedLearningObserver):
    def __init__(self, sink, schedule, input_writer):
        super().__init__(sink, 'Q1', 'B', schedule)
        self.input_writer = input_writer

    def selected(self, brain, state, values, index):
        super().selected(brain, state, values, index)
        used = state[-1]
        actual = self.features.visible
        if bool(used) != bool(actual) or type(used) is not int or not 0 <= used <= 10:
            raise ValueError('Illegal token or visibility mask change')
        self.input_writer.writerow((self.total['decisions'] - 1, used))
