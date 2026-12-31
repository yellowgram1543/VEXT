# Reference solution for the B7.7 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import bisect
import math


def as_of(history, moment, default=None):
    known = [value for time, value in history if time <= moment]
    return known[-1] if known else default


def training_table(events, histories, delay, default=0):
    return [[as_of(h.get(key, []), moment - delay, default) for h in histories] for key, moment in events]


def window_count(times, now, length):
    return bisect.bisect_right(times, now) - bisect.bisect_right(times, now - length)


def learn_state(rows):
    state = []
    for column in zip(*rows):
        known = [v for v in column if v is not None]
        mean = sum(known) / len(known)
        spread = math.sqrt(sum((v - mean) ** 2 for v in known) / len(known))
        state.append((mean, spread if spread > 0 else 1.0))
    return state


def transform(row, state):
    return [0.0 if v is None else (v - mean) / spread for v, (mean, spread) in zip(row, state)]


def skew_report(offline, online, tolerance=1e-6):
    columns = len(offline[0])
    different = lambda a, b: (a is None) != (b is None) or (a is not None and abs(a - b) > tolerance)
    return [sum(different(a[j], b[j]) for a, b in zip(offline, online)) / len(offline) for j in range(columns)]


class FeatureStore:
    def __init__(self):
        self.data = {}

    def write(self, name, version, key, time, value):
        history = self.data.setdefault((name, version), {}).setdefault(key, [])
        bisect.insort(history, (time, value), key=lambda pair: pair[0])

    def latest(self, name, version, key, now, max_age, default=None):
        for time, value in reversed(self.data[(name, version)].get(key, [])):
            if time <= now:
                return value if now - time <= max_age else default
        return default

    def table(self, features, events, max_age, default=None):
        return [[self.latest(name, version, key, moment, max_age, default) for name, version in features] for key, moment in events]
