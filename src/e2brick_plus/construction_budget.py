"""Charge cached visual work to a common cold-equivalent planning allowance."""
import time
from .dataset import graph_fingerprint


class TrialVisual:
    """Reuse global images, but charge each distinct trial state once.

    Repeated scoring of a previously observed state within one trial is free,
    just as it would be with an independent per-trial visual cache.
    """
    def __init__(self, shared):
        self.shared, self.calls, self.seen = shared, [], set()

    def __getattr__(self, name):
        return getattr(self.shared, name)

    def score(self, graph, source_id):
        key = (graph_fingerprint(graph), str(source_id))
        result = self.shared.score(graph, source_id)
        actual = self.shared.calls[-1]['seconds']
        cold = result['cold_seconds'] if key not in self.seen else 0.
        self.calls.append({'seconds': actual, 'cold_seconds': cold,
                           'first_in_trial': key not in self.seen, 'graph_sha256': key[0]})
        self.seen.add(key)
        return result


class ColdVisualBudgetMixin:
    def start_visual_budget(self, visual, first_call):
        self._budget_visual = visual
        self._budget_cursor = first_call
        self._visual_cache_credit = 0.

    def budget_seconds(self):
        visual = getattr(self, '_budget_visual', None)
        if visual is not None:
            calls = visual.calls[self._budget_cursor:]
            self._visual_cache_credit += sum(max(0., c['cold_seconds']-c['seconds']) for c in calls)
            self._budget_cursor = len(visual.calls)
        return time.monotonic()-self.started + getattr(self, '_visual_cache_credit', 0.)

    def available(self):
        return self.counts['checker_requests'] < self.max_checks and self.budget_seconds() < self.wall
