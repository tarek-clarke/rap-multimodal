"""RAP v9 topology with new features and newly trained routing weights."""
import math


def circuit():
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    qc = QuantumCircuit(13)
    x, theta = ParameterVector("x", 10), ParameterVector("theta", 26)
    edges = [(i, 10+i//3) for i in range(9)] + [(9, 0)]
    for layer in range(2):
        for i in range(10):
            qc.ry(x[i], i)
        for i in range(13):
            qc.ry(theta[layer*13+i], i)
        for a,b in edges if not layer else reversed(edges):
            qc.cx(b,a) if layer else qc.cx(a,b)
    return qc, x, theta


class AerRanker:
    def __init__(self, names, X, y, args):
        if not 2 <= len(names) <= 8:
            raise ValueError("3 output qubits require 2-8 routes")
        if args.aer_maxiter < 28 or args.aer_shots < 1:
            raise ValueError("require >=28 COBYLA evaluations and positive shots")
        import numpy as np
        from scipy.optimize import minimize
        from qiskit_aer import AerSimulator
        self.names = list(names)
        self.seed = args.seed
        self.shots = args.aer_shots
        self.sim = AerSimulator(method="statevector", device=args.aer_device,
                                max_parallel_threads=1)
        if args.aer_device not in self.sim.available_devices():
            raise RuntimeError(f"Aer {args.aer_device} not available; no fallback")
        qc, self.x, self.theta = circuit()
        self.train = qc.copy()
        self.train.save_probabilities([10,11,12])
        self.test = qc.copy()
        from qiskit import ClassicalRegister
        out = ClassicalRegister(3, "out")
        self.test.add_register(out)
        self.test.measure([10,11,12], list(out))
        # Collapse repeated training inputs without dropping their frequency.
        bins = {}
        for features, name in zip(X,y,strict=True):
            bins.setdefault(features, np.zeros(8))[self.names.index(name)] += 1

        def loss(weights):
            total = 0.
            for features, counts in bins.items():
                job = self.sim.run(self.bind(self.train, features, weights), shots=None)
                probs = job.result().data(0)["probabilities"]
                total -= float(counts @ np.log(np.maximum(probs, 1e-12)))
            return total / len(y)
        result = minimize(loss, np.random.default_rng(self.seed).uniform(-.5,.5,26),
                          method="COBYLA", options={"maxiter":args.aer_maxiter})
        if not np.isfinite(result.fun):
            raise RuntimeError("nonfinite VQC loss")
        self.weights = result.x.tolist()
        self.report = dict(weights=self.weights, loss=float(result.fun), nfev=int(result.nfev),
                           status=str(result.message), converged=bool(result.success),
                           device=args.aer_device, shots=self.shots, classes=self.names)

    def bind(self, qc, features, weights):
        angles = [math.pi * max(0., v) for v in features]
        return qc.assign_parameters({**dict(zip(self.x,angles)), **dict(zip(self.theta,weights))})

    def __call__(self, features):
        bound = self.bind(self.test, features, self.weights)
        counts = self.sim.run(bound, shots=self.shots, seed_simulator=self.seed).result().get_counts()
        votes = [counts.get(format(i, "03b"), 0) for i in range(8)]
        # Invalid top state: defer to the classical model.
        best = max(range(8), key=votes.__getitem__)
        if best >= len(self.names):
            return [], votes
        order = sorted(range(len(self.names)), key=lambda i: -votes[i])
        return [self.names[i] for i in order if votes[i]], votes
