"""Offline, cost-ordered RAP model dispatch over aligned frozen predictions."""
from bisect import bisect_left
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re

from .core import CHANNELS, FAULTS, align, load, predict


def gate(evidence):
    # No labels, injected fault flags or model outputs are available here.
    if len(evidence) != len(CHANNELS):
        return None
    scores = []
    for c in CHANNELS:
        p, q = evidence[c]
        if q < .8 or .2 < p < .8:
            return None
        scores.append(p)
    if min(scores) >= .8 or max(scores) <= .2:
        return sum(scores)/len(scores)
    return None


def features(e):
    # Ten inputs: presence, score and quality per channel, plus disagreement.
    x = []
    for c in CHANNELS:
        x.extend([int(c in e), *e.get(c, (0., 0.))])
    ps = [p for p, _ in e.values()]
    return tuple(x + [max(ps)-min(ps) if ps else 0.])


def oracle(options, label):
    # Binary correctness SLA = 1; ordered rank breaks ties even if all fail.
    for name, score in options.items():
        if (score >= .5) == label:
            return name, "lowest_cost_correct"
    return next(iter(options)), "all_incorrect_cost_tie"


def index(streams):
    return {g: ([s.time_ms for s in seq], seq) for g, seq in streams.items()}


def evidence_at(data, key, budget, targets, fault, delay):
    game, start, end = key
    times, seq = data.get(game, ([], []))
    return align(seq[bisect_left(times,start):bisect_left(times,end)],
                 end+budget, targets, fault, delay)


class Router:
    def __init__(self, raw, args):
        from sklearn.ensemble import RandomForestClassifier
        source, task, train, streams = load(raw, "train")
        test = load(raw)[2]
        base = index(streams)
        self.budget, self.delay = args.budget_ms, args.delay_ms
        self.candidates = {}
        self.hashes = {}
        for spec in args.candidate:
            name, sep, filename = spec.partition("=")
            if not sep or not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (
                    *self.candidates, "bypass", "abstain"):
                raise ValueError("expected unique NAME=signals.jsonl")
            candidate = Path(filename).read_bytes()
            csource, ctask, ctrain, signals = load(candidate, "train")
            if (source, task, train, test) != (csource, ctask, ctrain, load(candidate)[2]):
                raise ValueError(f"mismatched train/test windows or labels: {name}")
            self.candidates[name] = index(signals)
            self.hashes[name] = sha256(candidate).hexdigest()
        if len(self.candidates) < 2:
            raise ValueError("provide at least two ordered candidates")

        X, y = [], []
        self.audit = []
        for game, start, end, label in train:
            key = game, start, end
            for fault in ("clean", *FAULTS):
                targets = () if fault == "clean" else tuple(args.targets)
                e = evidence_at(base, key, self.budget, targets, fault, self.delay)
                if gate(e) is not None:
                    continue
                options = {}
                for name in self.candidates:
                    score = self.evaluate(name, key, targets, fault)
                    if score is not None:
                        options[name] = score
                if not options:
                    continue
                winner, reason = oracle(options, label)
                X.append(features(e))
                y.append(winner)
                self.audit.append(dict(game=game, start_ms=start, end_ms=end, fault=fault,
                                       features=X[-1], scores=options, label=label,
                                       winner=winner, reason=reason))
        if len(set(y)) < 2:
            raise ValueError("need at least two winning routes on training games")
        self.model = RandomForestClassifier(n_estimators=100, random_state=args.seed,
                                            n_jobs=1).fit(X, y)
        self.rank = lru_cache(maxsize=65536)(self._rank)
        self.aer = None
        if getattr(args, "aer", False):
            from .aer import AerRanker
            self.aer = AerRanker(self.candidates, X, y, args)
            self.simulate = lru_cache(maxsize=65536)(self.aer)

    def evaluate(self, name, key, targets, fault):
        e = evidence_at(self.candidates[name], key, self.budget, targets, fault, self.delay)
        if len(e) == 1:
            return next(iter(e.values()))[0]
        return predict("adaptive", e)[0]

    def _rank(self, x):
        probs = dict(zip(self.model.classes_, self.model.predict_proba([x])[0]))
        return sorted(self.candidates, key=lambda name: -probs.get(name, 0.))

    def dispatch(self, e, key, targets, fault, trace=None, ranker=None):
        score = gate(e)
        if score is not None:
            return score, "bypass", []
        attempted = []
        order = ranker(e) if ranker else self.rank(features(e))
        if trace is not None:
            ranking, votes = self.simulate(features(e))
            trace.update(votes=votes, forest_fallback=not ranking)
            order = ranking or order
        for name in order:
            attempted.append(name)
            score = self.evaluate(name, key, targets, fault)
            if score is not None:
                return score, name, attempted
        return None, "abstain", attempted
