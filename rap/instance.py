import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Instance:
    c: np.ndarray
    p: np.ndarray
    events: tuple
    gamma: int
    meta: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.c.shape[0]

    @property
    def K(self):
        return len(self.events)

    @property
    def budget(self):
        return min(self.gamma, self.K)

    @cached_property
    def cf(self):
        return self.c.ravel().astype(np.float64)

    @cached_property
    def pf(self):
        return self.p.ravel().astype(np.float64)

    @cached_property
    def pair_count(self):
        count = np.zeros(self.n * self.n, np.int64)
        for event in self.events:
            count[event] += 1
        return count

    @cached_property
    def disjoint(self):
        return bool(self.pair_count.max() <= 1)

    @cached_property
    def vulnerable(self):
        return self.pair_count > 0

    @cached_property
    def event_of_pair(self):
        if not self.disjoint:
            raise ValueError("event_of_pair is defined only for disjoint events")
        owner = np.full(self.n * self.n, -1, np.int64)
        for k, event in enumerate(self.events):
            owner[event] = k
        return owner

    @cached_property
    def pair_events(self):
        ptr = np.zeros(self.n * self.n + 1, np.int64)
        ptr[1:] = np.cumsum(self.pair_count)
        idx = np.empty(ptr[-1], np.int64)
        fill = ptr[:-1].copy()
        for k, event in enumerate(self.events):
            idx[fill[event]] = k
            fill[event] += 1
        return ptr, idx

    def nominal_cost(self, sigma):
        return float(self.c[np.arange(self.n), sigma].sum())

    def save(self, path):
        sizes = np.array([len(e) for e in self.events], np.int64)
        np.savez_compressed(
            Path(path),
            c=self.c,
            p=self.p,
            gamma=self.gamma,
            sizes=sizes,
            pairs=np.concatenate(self.events),
            meta=json.dumps(self.meta),
        )

    @classmethod
    def load(cls, path):
        with np.load(Path(path)) as data:
            bounds = np.cumsum(data["sizes"])[:-1]
            events = tuple(np.split(data["pairs"], bounds))
            return cls(
                c=data["c"],
                p=data["p"],
                events=events,
                gamma=int(data["gamma"]),
                meta=json.loads(str(data["meta"])),
            )
