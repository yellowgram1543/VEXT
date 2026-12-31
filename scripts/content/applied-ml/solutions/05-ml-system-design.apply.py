# Reference solution for the B7.5 Apply stage. Used only by verify_chapter.py; never shipped to learners.
import hashlib
import heapq
import numpy as np


def total_cost(y, p, threshold, false_alarm, missed):
    alarm = np.asarray(p) >= threshold
    y = np.asarray(y)
    return float(false_alarm * np.sum(alarm & (y == 0)) + missed * np.sum(~alarm & (y == 1)))


def best_threshold(y, p, false_alarm, missed):
    candidates = np.append(np.unique(p), np.inf)
    costs = [total_cost(y, p, t, false_alarm, missed) for t in candidates]
    return float(candidates[int(np.argmin(costs))])


def percentile(values, q):
    values = np.sort(values)
    return float(values[max(int(np.ceil(q / 100 * len(values))), 1) - 1])


def queue(arrivals, service, servers):
    free, latency = [0.0] * servers, []
    for arrival, work in zip(arrivals, service):
        start = max(arrival, heapq.heappop(free))
        heapq.heappush(free, start + work)
        latency.append(start + work - arrival)
    return np.array(latency)


def servers_needed(arrivals, service, limit, q=99):
    servers = 1
    while percentile(queue(arrivals, service, servers), q) > limit:
        servers += 1
    return servers


def bucket(user, salt, parts=100):
    return int(hashlib.md5(f"{salt}:{user}".encode()).hexdigest(), 16) % parts


def canary(old_bad, old_n, new_bad, new_n, minimum=1000):
    if new_n < minimum:
        return "wait"
    p = (old_bad + new_bad) / (old_n + new_n)
    se = (p * (1 - p) * (1 / old_n + 1 / new_n)) ** 0.5
    if se == 0:
        return "continue"
    return "roll back" if (new_bad / new_n - old_bad / old_n) / se > 2 else "continue"
