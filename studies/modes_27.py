"""Notebook 27 (The order things are learned): data, closed form and training loop for deep linear networks.

Replicates the setting of Saxe, McClelland and Ganguli 2013 (https://arxiv.org/abs/1312.6120): a linear network with
whitened inputs, trained by full-batch gradient descent on a tree-structured set of items and properties.

Plain numpy, float64, batched over seeds. The loop follows notebook 15's pattern (seeded, checkpoints on a log-spaced
grid, one table row per checkpoint). PyTorch is not needed: the gradients of a product of matrices are short to write
by hand, and the optional `model` extra is not installed in the base environment.

Units. The loss is 0.5 * ||Yhat - Y||_F^2 over the whole item set, the inputs are the 8 one-hot items, so the
input correlation matrix is the identity and the strength of a mode is a singular value of Y. Time is t = eta * step.
With these units the time constant of the paper is tau = 1.
"""
from __future__ import annotations

import numpy as np

ITEMS = ["canary", "robin", "salmon", "sunfish", "oak", "pine", "rose", "daisy"]
PROPERTIES = (["can grow", "can move", "has roots", "can fly", "can swim", "is tall", "blooms"]
              + ["is yellow", "has a red breast", "swims upstream", "is flat", "has acorns", "has needles", "has thorns",
                 "has white petals"])
GROUPS = [(0, 2), (2, 4), (4, 6), (6, 8)]  # bird, fish, tree, flower
MODE_NAMES = ["living thing", "animal vs plant", "bird vs fish", "tree vs flower", "canary vs robin", "salmon vs sunfish",
              "oak vs pine", "rose vs daisy"]


def tree_matrix() -> np.ndarray:
    """Properties by items, 15 x 8, entries 0 or 1. One property per node of the tree: root, 2 kinds, 4 groups, 8 items."""
    y = np.zeros((15, 8))
    y[0, :] = 1
    y[1, :4] = 1
    y[2, 4:] = 1
    for i, (a, b) in enumerate(GROUPS):
        y[3 + i, a:b] = 1
    y[7:, :] = np.eye(8)
    return y


def haar_modes() -> np.ndarray:
    """Item-side directions of the tree's own contrasts, 8 x 8 (columns). They are exact right singular vectors of tree_matrix."""
    v = np.zeros((8, 8))
    v[:, 0] = 1 / np.sqrt(8)
    v[:4, 1], v[4:, 1] = 1 / np.sqrt(8), -1 / np.sqrt(8)
    v[0:2, 2], v[2:4, 2] = 0.5, -0.5
    v[4:6, 3], v[6:8, 3] = 0.5, -0.5
    for k, (a, b) in enumerate(GROUPS):
        v[a, 4 + k], v[b - 1, 4 + k] = 1 / np.sqrt(2), -1 / np.sqrt(2)
    return v


def modes_of(y: np.ndarray, v: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(U, s, V) with y = U diag(s) V^T for the tree's own modes. U is outputs x 8. Strength s_k = |y v_k|; zero modes get a zero column."""
    v = haar_modes() if v is None else v
    yv = y @ v
    s = np.linalg.norm(yv, axis=0)
    u = np.divide(yv, s, out=np.zeros_like(yv), where=s > 1e-12)
    return u, s, v


def equal_strength_matrix(y: np.ndarray) -> np.ndarray:
    """Same modes as y, all strengths set to one value with the same total energy (Frobenius norm). Built, not shuffled."""
    u, s, v = modes_of(y)
    return u @ np.diag(np.full(len(s), np.sqrt(np.mean(s**2)))) @ v.T


def remove_mode(y: np.ndarray, k: int = 0) -> np.ndarray:
    """y with mode k taken out (other modes untouched, since the modes are orthogonal)."""
    u, s, v = modes_of(y)
    s2 = s.copy()
    s2[k] = 0.0
    return u @ np.diag(s2) @ v.T


# ---- closed form ------------------------------------------------------------------------------------------------

def theory_curve(t: np.ndarray, s: float, u0: float, n_weight_layers: int = 2) -> np.ndarray:
    """Strength of a mode over time from the balanced start. Closed form for 2 weight matrices, ODE for more.

    Two matrices: u(t) = s e^{2st} / (e^{2st} - 1 + s/u0)  (tau = 1). More: du/dt = L u^{2-2/L} (s - u), integrated.
    """
    t = np.asarray(t, dtype=float)
    if n_weight_layers == 1:
        return s - (s - u0) * np.exp(-t)
    if n_weight_layers == 2:
        e = np.exp(np.minimum(2 * s * t, 700))
        return s * e / (e - 1 + s / u0)
    from scipy.integrate import solve_ivp
    big_l = n_weight_layers
    sol = solve_ivp(lambda _, u: big_l * np.maximum(u, 0) ** (2 - 2 / big_l) * (s - u), (0, t.max()), [u0], t_eval=t,
                    rtol=1e-9, atol=1e-12)
    return sol.y[0]


def half_time_theory(s: float, u0: float) -> float:
    """Closed-form time to half strength, two weight matrices: (1 / 2s) ln(s/u0 - 1). Zero if the mode starts above half."""
    return float(np.log(s / u0 - 1) / (2 * s)) if u0 < s / 2 else 0.0


def half_time_one_over_s(s: float, s_ref: float, t_ref: float) -> float:
    """The plain 1/s rule, scaled to agree with the closed form at s_ref."""
    return t_ref * s_ref / s


# ---- training ---------------------------------------------------------------------------------------------------

def orthogonal(rng: np.random.Generator, n: int, size: int) -> np.ndarray:
    """size random orthogonal n x n matrices, shape (size, n, n)."""
    q, r = np.linalg.qr(rng.standard_normal((size, n, n)))
    return q * np.sign(np.diagonal(r, axis1=1, axis2=2))[:, None, :]


def init_decoupled(y: np.ndarray, u0: float | np.ndarray, n_layers: int, seeds: list[int], hidden: int = 8) -> list[np.ndarray]:
    """Balanced decoupled start (Saxe et al. 2013): every mode begins at strength u0 exactly. Weights have shape (seeds, a, b).

    u0 may be an array with one value per mode (0 keeps a mode switched off). The random orthogonal matrices between the
    layers change nothing about the dynamics, which is the point of the construction; seeds vary only those.
    """
    u, s, v = modes_of(y)
    u0 = np.broadcast_to(np.asarray(u0, dtype=float), s.shape)
    a = u0 ** (1.0 / n_layers)
    out = y.shape[0]
    if n_layers == 1:
        return [np.broadcast_to(u @ np.diag(u0) @ v.T, (len(seeds), out, 8)).copy()]
    qs = [np.stack([orthogonal(np.random.default_rng(sd * 1000 + k), hidden, 1)[0] for sd in seeds]) for k in range(n_layers - 1)]
    ws = [qs[0] @ np.diag(a) @ v.T]
    for k in range(1, n_layers - 1):
        ws.append(qs[k] @ np.diag(a) @ qs[k - 1].transpose(0, 2, 1))
    ws.append(u @ np.diag(a) @ qs[-1].transpose(0, 2, 1))
    return [np.array(np.broadcast_to(w, (len(seeds),) + w.shape[-2:])) for w in ws]


def init_random(n_layers: int, seeds: list[int], out: int = 15, hidden: int = 8, typical: float = 1e-3) -> list[np.ndarray]:
    """Small random Gaussian start. The std is set so a typical mode strength is about `typical`, whatever the depth."""
    sigma = (typical / hidden ** ((n_layers - 1) / 2)) ** (1 / n_layers)
    shapes = [(hidden if n_layers > 1 else out, 8)] + [(hidden, hidden)] * max(n_layers - 2, 0) + ([(out, hidden)] if n_layers > 1 else [])
    return [np.stack([np.random.default_rng([sd, k]).standard_normal(sh) * sigma for sd in seeds]) for k, sh in enumerate(shapes)]


def product(ws: list[np.ndarray]) -> np.ndarray:
    """W_L ... W_1, shape (seeds, out, 8). The network's map from one-hot items to properties."""
    m = ws[0]
    for w in ws[1:]:
        m = w @ m
    return m


def linear_step(ws: list[np.ndarray], y: np.ndarray, eta: float) -> None:
    """One full-batch gradient step on 0.5 ||W_L ... W_1 - Y||^2, in place, for every seed at once."""
    n = len(ws)
    pre = [None] * n  # pre[k] = W_{k-1} ... W_1 (None means the identity)
    acc = None
    for k in range(n):
        pre[k] = acc
        acc = ws[k] if acc is None else ws[k] @ acc
    err = acc - y
    post = None  # W_L ... W_{k+1}
    grads = [None] * n
    for k in range(n - 1, -1, -1):
        g = err if post is None else post.transpose(0, 2, 1) @ err
        grads[k] = g if pre[k] is None else g @ pre[k].transpose(0, 2, 1)
        post = ws[k] if post is None else post @ ws[k]
    for w, g in zip(ws, grads):
        w -= eta * g


ACTIVATIONS = {"tanh": (np.tanh, lambda x: 1 - np.tanh(x) ** 2), "relu": (lambda x: np.maximum(x, 0), lambda x: (x > 0) * 1.0)}


def nonlinear_step(ws: list[np.ndarray], y: np.ndarray, eta: float, act: str) -> None:
    """One gradient step for a network with one hidden layer and no biases: Yhat = W2 f(W1 X), X = identity."""
    f, df = ACTIVATIONS[act]
    w1, w2 = ws
    h = f(w1)
    err = w2 @ h - y
    g2 = err @ h.transpose(0, 2, 1)
    g1 = (w2.transpose(0, 2, 1) @ err) * df(w1)
    w1 -= eta * g1
    w2 -= eta * g2


def output_map(ws: list[np.ndarray], act: str | None) -> np.ndarray:
    """The network's outputs for the 8 one-hot items, (seeds, out, 8)."""
    if act is None:
        return product(ws)
    return ws[1] @ ACTIVATIONS[act][0](ws[0])


def checkpoint_steps(n_steps: int, n_points: int) -> np.ndarray:
    """Step 0, then about n_points log-spaced steps from 1 to n_steps."""
    return np.unique(np.concatenate([[0], np.round(np.geomspace(1, n_steps, n_points)).astype(int)]))


def train_modes(y: np.ndarray, ws: list[np.ndarray], t_max: float, eta: float = 1e-3, act: str | None = None,
                n_points: int = 300, u: np.ndarray | None = None, v: np.ndarray | None = None) -> dict:
    """Train and record mode strengths at log-spaced checkpoints. Returns steps, t, strengths (seeds, ckpts, modes), final loss.

    Strength of mode k at a checkpoint is u_k^T Yhat v_k, where Yhat is the network's output on the 8 items. The modes (u, v)
    default to the tree's own modes of y; pass them in to read a changed data set on the original modes.
    """
    if u is None:
        u, _, v = modes_of(y)
    n_steps = int(round(t_max / eta))
    keep = set(checkpoint_steps(n_steps, n_points).tolist())
    steps, rows = [], []
    for step in range(n_steps + 1):
        if step in keep:
            m = output_map(ws, act)
            rows.append(np.einsum("ok,sop,pk->sk", u, m, v))
            steps.append(step)
        if step < n_steps:
            if act is None:
                linear_step(ws, y, eta)
            else:
                nonlinear_step(ws, y, eta, act)
    final_loss = 0.5 * np.sum((output_map(ws, act) - y) ** 2, axis=(1, 2))
    return {"steps": np.array(steps), "t": np.array(steps) * eta, "strength": np.stack(rows, axis=1), "final_loss": final_loss}


# ---- reading the curves -------------------------------------------------------------------------------------------

def half_times(t: np.ndarray, strength: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Time each mode first reaches half its final strength s/2, by linear interpolation. strength: (seeds, ckpts, modes).

    Returns (seeds, modes). NaN if never reached; 0 if the mode starts at or above half. Modes with s = 0 give NaN.
    """
    n_seeds, _, n_modes = strength.shape
    out = np.full((n_seeds, n_modes), np.nan)
    for i in range(n_seeds):
        for k in range(n_modes):
            if s[k] <= 1e-9:
                continue
            x = strength[i, :, k]
            half = s[k] / 2
            if x[0] >= half:
                out[i, k] = 0.0
                continue
            above = np.flatnonzero(x >= half)
            if len(above):
                j = above[0]
                out[i, k] = t[j - 1] + (half - x[j - 1]) / (x[j] - x[j - 1]) * (t[j] - t[j - 1])
    return out


def r_squared(observed: np.ndarray, predicted: np.ndarray) -> float:
    """1 - SSE / SST, pooled over every point given."""
    observed, predicted = np.asarray(observed), np.asarray(predicted)
    return float(1 - np.sum((observed - predicted) ** 2) / np.sum((observed - observed.mean()) ** 2))


# ---- the plumbing problem -----------------------------------------------------------------------------------------

def planted_problem(strengths: tuple[float, ...], size: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A size x size problem with planted mode strengths. Returns (Y, U, s, V) with random orthogonal U and V."""
    rng = np.random.default_rng(seed)
    u, v = orthogonal(rng, size, 2)
    s = np.zeros(size)
    s[:len(strengths)] = strengths
    return u @ np.diag(s) @ v.T, u, s, v


def run_plumbing(strengths: tuple[float, ...] = (4.0, 1.0), u0: float = 1e-3, t_max: float = 10.0, eta: float = 1e-3,
                 seeds: tuple[int, ...] = (0, 1, 2)) -> dict:
    """Train the planted problem with the decoupled start and read back strengths and half-strength times."""
    y, u, s, v = planted_problem(strengths)
    u0s = np.where(s > 0, u0, 0.0)
    ws = init_decoupled_square(y, u, s, v, u0s, list(seeds))
    res = train_modes(y, ws, t_max, eta, u=u, v=v)
    ht = half_times(res["t"], res["strength"], s)
    return {"s": s, "t": res["t"], "strength": res["strength"], "half_time": ht, "final": res["strength"][:, -1, :],
            "final_loss": res["final_loss"]}


def init_decoupled_square(y, u, s, v, u0s, seeds):
    """Decoupled start for a square problem with a hidden layer as wide as the problem (two weight matrices)."""
    n = y.shape[0]
    a = np.sqrt(u0s)
    q = np.stack([orthogonal(np.random.default_rng(sd), n, 1)[0] for sd in seeds])
    w1 = q @ np.diag(a) @ v.T
    w2 = u @ np.diag(a) @ q.transpose(0, 2, 1)
    return [np.ascontiguousarray(w1), np.ascontiguousarray(w2)]
