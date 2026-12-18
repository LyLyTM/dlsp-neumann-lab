"""Pure-Python simulation of the DLSP Neumann/Picard solver mechanism.

Deep Latent State Propagation (arXiv:2612.23076) carries a continuous latent
state from token to token.  Training must backpropagate through that chain:
the paper compares a parallel W-term Neumann backward solver (Neumann-4)
against exact reverse-time BPTT, and uses parallel Picard iteration to speed
up prefill at inference.

This module linearises the state transition,

    s_t = J s_{t-1} + u_t,        s_{-1} = 0,

so every quantity has an exact oracle:

* forward states by sequential unroll,
* exact adjoint (Reverse-BPTT)  lam_t = g_t + J^T lam_{t+1},
* W-term Neumann adjoint        lam_t^(W) = sum_{k<W} (J^T)^k g_{t+k},
* Picard (Jacobi) parallel prefill iteration,
* closed-form geometric error bound  rho^W / (1 - rho)  for ||J|| <= rho.

The point of the lab is to find where the truncation is harmless and where
it is not: as a function of the spectral radius / operator norm of J, of
non-normality (spectral radius << norm), of horizon, of gradient alignment,
and of time-varying Jacobians.  No third-party libraries.
"""

import math
import random

# ---------------------------------------------------------------- vectors


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(dot(a, a))


def add(a, b):
    return [x + y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scale(a, c):
    return [c * x for x in a]


def matvec(J, v):
    return [dot(row, v) for row in J]


def matTvec(J, v):
    d = len(J)
    return [sum(J[i][j] * v[i] for i in range(d)) for j in range(d)]


def frobenius(J):
    return math.sqrt(sum(x * x for row in J for x in row))


def operator_norm(J, iters=200, seed=0):
    """Power iteration on J^T J."""
    rng = random.Random(seed)
    d = len(J)
    v = [rng.gauss(0, 1) for _ in range(d)]
    v = scale(v, 1.0 / norm(v))
    for _ in range(iters):
        w = matTvec(J, matvec(J, v))
        n = norm(w)
        if n == 0:
            return 0.0
        v = scale(w, 1.0 / n)
    return norm(matvec(J, v))


# ------------------------------------------------------------- Jacobians


def rotation_blocks(d, rho, angle=0.7):
    """Normal J: rho * block-diagonal rotation.  ||J|| = rho exactly."""
    J = [[0.0] * d for _ in range(d)]
    c, s = math.cos(angle), math.sin(angle)
    for i in range(0, d - 1, 2):
        J[i][i] = rho * c
        J[i][i + 1] = -rho * s
        J[i + 1][i] = rho * s
        J[i + 1][i + 1] = rho * c
    if d % 2:
        J[d - 1][d - 1] = rho
    return J


def diagonal(d, rho, spread=0.5):
    """Normal J with eigenvalues rho * spread^(i/(d-1)): only top mode is rho."""
    J = [[0.0] * d for _ in range(d)]
    for i in range(d):
        J[i][i] = rho * (spread ** (i / max(1, d - 1)))
    return J


def jordan(d, rho, superdiag=1.0):
    """Non-normal J: eigenvalue rho (multiplicity d) but norm >> rho.

    J = rho*I + superdiag*N with N the nilpotent shift.  Spectral radius is
    rho, yet ||J^k|| grows polynomially before it decays -- the classic
    transient-growth trap for Neumann truncation bounds stated via rho.
    """
    J = [[0.0] * d for _ in range(d)]
    for i in range(d):
        J[i][i] = rho
        if i + 1 < d:
            J[i][i + 1] = superdiag
    return J


def shear(d, rho, kappa):
    """Non-normal J = rho * (I + kappa e0 e1^T) embedded in d dims (d>=2)."""
    J = rotation_blocks(d, rho)
    J[0][1] += rho * kappa
    return J


def random_matrix(d, rho, rng):
    """Gaussian J rescaled so operator norm is exactly rho (generic, mild
    non-normality)."""
    J = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(d)]
    n = operator_norm(J, seed=rng.randrange(1 << 30))
    return [[x * rho / n for x in row] for row in J]


# ------------------------------------------------------------- forward


def forward(J, us):
    """Exact sequential unroll.  us[t] is the per-token input."""
    d = len(J)
    s = [0.0] * d
    states = []
    for u in us:
        s = add(matvec(J, s), u)
        states.append(list(s))
    return states


def picard(J, us, iters):
    """Parallel Picard (Jacobi) prefill: s_t <- J s_{t-1} + u_t for all t at
    once, starting from s_t = u_t.  Exact after T iterations; error contracts
    like ||J||^iters away from the boundary."""
    states = [list(u) for u in us]
    for _ in range(iters):
        prev = states
        states = []
        for t, u in enumerate(us):
            base = prev[t - 1] if t > 0 else [0.0] * len(J)
            states.append(add(matvec(J, base), u))
    return states


def picard_iters_to_tol(J, us, tol=1e-6, max_iters=10000):
    exact = forward(J, us)
    scale_ref = max(norm(s) for s in exact) or 1.0
    states = [list(u) for u in us]
    for it in range(1, max_iters + 1):
        prev = states
        states = []
        for t, u in enumerate(us):
            base = prev[t - 1] if t > 0 else [0.0] * len(J)
            states.append(add(matvec(J, base), u))
        err = max(norm(sub(a, b)) for a, b in zip(states, exact)) / scale_ref
        if err <= tol:
            return it, err
    return max_iters, err


# ------------------------------------------------------------- adjoints


def adjoint_exact(J, gs):
    """Reverse-BPTT: lam_t = g_t + J^T lam_{t+1}, lam_T = 0."""
    T = len(gs)
    d = len(J)
    lam = [0.0] * d
    out = [None] * T
    for t in range(T - 1, -1, -1):
        lam = add(gs[t], matTvec(J, lam))
        out[t] = list(lam)
    return out


def adjoint_neumann(J, gs, W):
    """W-term Neumann truncation: lam_t = sum_{k=0}^{W-1} (J^T)^k g_{t+k}.

    W=1 is the stateless gradient (no credit assignment across tokens);
    W>=T is exact.  Neumann-4 in the paper is W=4.
    """
    T = len(gs)
    out = []
    for t in range(T):
        # Horner from the far end: v = g_{t+W-1}; v = g_{t+k} + J^T v ...
        v = [0.0] * len(J)
        for k in range(min(W, T - t) - 1, -1, -1):
            v = add(gs[t + k], matTvec(J, v) if k < min(W, T - t) - 1 else [0.0] * len(J))
        out.append(v)
    return out


def adjoint_neumann_timevarying(Js, gs, W):
    """Neumann truncation with per-step Jacobians J_t (s_t = J_t s_{t-1}+u_t).

    lam_t = sum_{k<W} (J_{t+1}^T ... J_{t+k}^T) g_{t+k}.
    """
    T = len(gs)
    out = []
    for t in range(T):
        acc = list(gs[t])
        term = list(gs[t])
        # term_k = (J_{t+1}^T ... J_{t+k}^T) g_{t+k}; build iteratively:
        # v_k = J_{t+k}^T g_{t+k} is not enough -- need full product, so
        # accumulate from the far end.
        acc = [0.0] * len(gs[t])
        v = [0.0] * len(gs[t])
        for k in range(min(W, T - t) - 1, -1, -1):
            v = add(gs[t + k], v if k == min(W, T - t) - 1 else v)
            if k > 0:
                v = matTvec(Js[t + k], v)
        acc = v
        out.append(acc)
    return out


def adjoint_exact_timevarying(Js, gs):
    T = len(gs)
    lam = [0.0] * len(gs[0])
    out = [None] * T
    for t in range(T - 1, -1, -1):
        lam = add(gs[t], matTvec(Js[t + 1], lam) if t + 1 < T else [0.0] * len(lam))
        out[t] = list(lam)
    return out


def rel_error(approx, exact):
    num = math.sqrt(sum(dot(sub(a, b), sub(a, b)) for a, b in zip(approx, exact)))
    den = math.sqrt(sum(dot(b, b) for b in exact)) or 1.0
    return num / den


def cosine(a_list, b_list):
    num = sum(dot(a, b) for a, b in zip(a_list, b_list))
    da = math.sqrt(sum(dot(a, a) for a in a_list)) or 1.0
    db = math.sqrt(sum(dot(b, b) for b in b_list)) or 1.0
    return num / (da * db)


def geometric_bound(rho, W):
    """Relative tail bound for ||J||<=rho<1 with unit-norm aligned g:
    sum_{k>=W} rho^k / sum_{k>=0} rho^k = rho^W.  Absolute tail per unit g
    is rho^W/(1-rho)."""
    if rho >= 1:
        return float("inf")
    return rho ** W / (1.0 - rho)


def make_gs(T, d, rng, mode="random", J=None):
    if mode == "random":
        return [[rng.gauss(0, 1) for _ in range(d)] for _ in range(T)]
    if mode == "aligned":
        # Same vector every step: worst case for truncation (tails add up).
        v = [rng.gauss(0, 1) for _ in range(d)]
        v = scale(v, math.sqrt(d) / norm(v))
        return [list(v) for _ in range(T)]
    if mode == "alternating":
        v = [rng.gauss(0, 1) for _ in range(d)]
        v = scale(v, math.sqrt(d) / norm(v))
        return [scale(v, 1.0 if t % 2 == 0 else -1.0) for t in range(T)]
    raise ValueError(mode)


# ------------------------------------------------- training with bias


def scalar_gradient_field(rho_true=0.9, W=4, noise=1.0, T=128, seed=0,
                          grid=None):
    """Loss and W-term Neumann gradient as a function of a scalar decay rho.

    Targets come from rho_true plus fixed observation noise, so the residual
    at the optimum is nonzero and truncation can move the fixed point
    (with noiseless realisable targets every W shares the exact optimum,
    because g = 0 there).  Returns list of (rho, loss, grad_W, grad_exact).
    """
    rng = random.Random(seed)
    us = [rng.gauss(0, 1) for _ in range(T)]
    s, ys = 0.0, []
    for u in us:
        s = rho_true * s + u
        ys.append(s + noise * rng.gauss(0, 1))
    if grid is None:
        grid = [i / 200 for i in range(0, 199)]  # 0 .. 0.99
    rows = []
    for rho in grid:
        s, states = 0.0, []
        for u in us:
            s = rho * s + u
            states.append(s)
        gs = [2.0 * (states[t] - ys[t]) / T for t in range(T)]
        loss = sum((states[t] - ys[t]) ** 2 for t in range(T)) / T
        grads = []
        for Wterms in (W, T):
            grad = 0.0
            for t in range(T):
                acc, term = 0.0, 1.0
                for k in range(Wterms):
                    if t + k >= T:
                        break
                    acc += term * gs[t + k]
                    term *= rho
                grad += acc * (states[t - 1] if t > 0 else 0.0)
            grads.append(grad)
        rows.append((rho, loss, grads[0], grads[1]))
    return rows


def scalar_fixed_point(rho_true=0.9, W=4, noise=1.0, T=128, seed=0):
    """(rho*_W, loss at rho*_W, rho*_exact, min loss) by grid + sign change.

    rho*_W is where the truncated gradient crosses zero (linear interp.);
    the exact optimum minimises loss on the same grid.
    """
    rows = scalar_gradient_field(rho_true, W, noise, T, seed)
    rho_exact, loss_min = min(((r, l) for r, l, _, _ in rows), key=lambda x: x[1])
    rho_w = None
    for (r0, _, g0, _), (r1, _, g1, _) in zip(rows, rows[1:]):
        if g0 == 0 or g0 * g1 < 0:
            rho_w = r0 + (r1 - r0) * abs(g0) / (abs(g0) + abs(g1))
            break
    if rho_w is None:
        rho_w = min(rows, key=lambda row: abs(row[2]))[0]
    loss_w = min(rows, key=lambda row: abs(row[0] - rho_w))[1]
    return rho_w, loss_w, rho_exact, loss_min


# ------------------------------------------- state benefit (NoState gap)


def state_benefit(rho, T=512, seed=0, obs_noise=0.0):
    """Toy next-token task with a hidden AR(1) driver.

    x_t = rho x_{t-1} + e_t (unit innovation).  A stateless predictor sees
    only the current token embedding proxy and predicts 0 for the driver
    component; a state-carrying predictor knows x_{t-1} exactly and predicts
    rho x_{t-1}.  Returns (mse_stateless, mse_state): ratio 1/(1-rho^2)... in
    variance terms stateless pays Var(x)=1/(1-rho^2), state pays 1.
    With observation noise on the carried state the gain shrinks.
    """
    rng = random.Random(seed)
    x = 0.0
    se_state = se_stateless = 0.0
    n = 0
    for t in range(T):
        e = rng.gauss(0, 1)
        x_new = rho * x + e
        if t >= 50:
            pred_state = rho * (x + obs_noise * rng.gauss(0, 1))
            se_state += (x_new - pred_state) ** 2
            se_stateless += x_new ** 2
            n += 1
        x = x_new
    return se_stateless / n, se_state / n


# ------------------------------------------------------- cost inversion


def invert_speedup(speedup, sequential_fraction=None):
    """Amdahl inversion: if removing/parallelising a fraction f of the work
    gives speedup S, then f = 1 - 1/S (when the rest is untouched)."""
    return 1.0 - 1.0 / speedup


def picard_speedup(T, iters, parallel_width):
    """Prefill cost model: sequential = T unit steps; Picard = iters passes
    each costing ceil(T/width) unit steps (plus same per-token compute,
    folded into the unit).  Returns sequential/Picard."""
    picard_cost = iters * math.ceil(T / parallel_width)
    return T / picard_cost


def ppl_reduction_to_nats(pct):
    """A p% perplexity reduction is -ln(1-p/100) nats/token of CE gain."""
    return -math.log(1.0 - pct / 100.0)
