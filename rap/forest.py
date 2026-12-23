"""Predict the reliability of each available channel, not the event label."""
from functools import lru_cache
from .core import CHANNELS, align, load


def features(e):
    return [v for c in CHANNELS for v in e.get(c, (-1, -1))]


def fit(raw, seed, budget):
    from sklearn.ensemble import RandomForestClassifier

    _, _, windows, streams = load(raw, "train")
    X, y = [], []
    for game, start, end, label in windows:
        evidence = align((s for s in streams[game] if start <= s.time_ms < end), end+budget)
        for i, channel in enumerate(CHANNELS):
            if channel in evidence:
                X.append(features(evidence) + [i])
                y.append(int((evidence[channel][0] >= .5) == label))
    if len(set(y)) < 2:
        raise ValueError("forest needs correct and incorrect training decisions")
    model = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1).fit(X, y)

    @lru_cache(maxsize=65536)
    def choose(values):
        ids = [i for i in range(len(CHANNELS)) if values[2*i] >= 0]
        probs = model.predict_proba([list(values)+[i] for i in ids])
        return CHANNELS[ids[max(range(len(ids)), key=lambda k: probs[k][1])]]

    def route(e):
        if not e:
            return None, "missing"
        channel = choose(tuple(features(e)))
        return e[channel][0], channel
    return route
