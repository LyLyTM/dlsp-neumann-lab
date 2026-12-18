"""Benchmark: where is Neumann-4 exact enough, and where does it break?

10 tables, pure Python, fixed seeds.  Run: python3 benchmarks/bench_dlsp_neumann.py
"""

import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dlsp_neumann_lab.core import (  # noqa: E402
    adjoint_exact,
    adjoint_exact_timevarying,
    adjoint_neumann,
    adjoint_neumann_timevarying,
    cosine,
    diagonal,
    forward,
    geometric_bound,
    invert_speedup,
    jordan,
    make_gs,
    norm,
    operator_norm,
    picard_iters_to_tol,
    picard_speedup,
    ppl_reduction_to_nats,
    random_matrix,
    rel_error,
    rotation_blocks,
    scalar_fixed_point,
    shear,
    state_benefit,
    sub,
)

T, D = 256, 16
SEEDS = range(4)


def avg_rel_err(make_J, W, mode="random"):
    errs, coss = [], []
    for seed in SEEDS:
        rng = random.Random(1000 + seed)
        J = make_J(rng)
        gs = make_gs(T, D, rng, mode=mode)
        exact = adjoint_exact(J, gs)
        approx = adjoint_neumann(J, gs, W)
        errs.append(rel_error(approx, exact))
        coss.append(cosine(approx, exact))
    return sum(errs) / len(errs), sum(coss) / len(coss)


def main():
    t0 = time.time()
    print("# dlsp-neumann-lab benchmark (T=256, d=16, 4 seeds unless noted)\n")

    print("## 1. Neumann-4 relative gradient error vs spectral radius (normal J, random g)")
    print("| rho | rel err W=4 | cosine | bound rho^4 | abs tail bound rho^4/(1-rho) |")
    print("|---|---|---|---|---|")
    for rho in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999):
        err, cos = avg_rel_err(lambda rng, rho=rho: rotation_blocks(D, rho), 4)
        print(f"| {rho} | {err:.4f} | {cos:.4f} | {rho**4:.4f} | {geometric_bound(rho, 4):.3f} |")

    print("\n## 2. Error vs number of Neumann terms W")
    print("| rho | " + " | ".join(f"W={W}" for W in (1, 2, 3, 4, 6, 8, 12, 16, 32)) + " |")
    print("|---|" + "---|" * 9)
    for rho in (0.7, 0.9, 0.99):
        cells = []
        for W in (1, 2, 3, 4, 6, 8, 12, 16, 32):
            err, _ = avg_rel_err(lambda rng, rho=rho: rotation_blocks(D, rho), W)
            cells.append(f"{err:.4f}")
        print(f"| {rho} | " + " | ".join(cells) + " |")

    print("\n## 3. Horizon T at rho=0.9, W=4 (truncation vs finite horizon)")
    print("| T | rel err |")
    print("|---|---|")
    global T
    T_saved = T
    for horizon in (4, 8, 16, 64, 256, 1024):
        T = horizon
        err, _ = avg_rel_err(lambda rng: rotation_blocks(D, 0.9), 4)
        print(f"| {horizon} | {err:.4f} |")
    T = T_saved

    print("\n## 4. Non-normality: same spectral radius, different norm (W=4)")
    print("| J | rho_spec | ||J|| | rel err | cosine |")
    print("|---|---|---|---|---|")
    cases = [
        ("rotation rho=0.5", lambda rng: rotation_blocks(D, 0.5), 0.5),
        ("diagonal rho=0.9 spread .5", lambda rng: diagonal(D, 0.9), 0.9),
        ("random ||J||=0.9", lambda rng: random_matrix(D, 0.9, rng), None),
        ("shear rho=0.5 kappa=2", lambda rng: shear(D, 0.5, 2.0), 0.5),
        ("shear rho=0.5 kappa=8", lambda rng: shear(D, 0.5, 8.0), 0.5),
        ("jordan rho=0.5 super=0.5", lambda rng: jordan(D, 0.5, 0.5), 0.5),
        ("jordan rho=0.5 super=1", lambda rng: jordan(D, 0.5, 1.0), 0.5),
        ("jordan rho=0.9 super=1", lambda rng: jordan(D, 0.9, 1.0), 0.9),
    ]
    for name, make, rho_spec in cases:
        err, cos = avg_rel_err(make, 4)
        J = make(random.Random(0))
        print(f"| {name} | {rho_spec if rho_spec else '-'} | {operator_norm(J):.3f} | {err:.4f} | {cos:.4f} |")

    print("\n## 5. Gradient alignment at rho=0.9, W=4 (J=rho*I worst-case geometry)")
    print("| g mode | rel err | cosine | abs tail / max||g|| |")
    print("|---|---|---|---|")
    for mode in ("random", "aligned", "alternating"):
        err, cos = avg_rel_err(lambda rng: rotation_blocks(D, 0.9, angle=0.0), 4, mode=mode)
        rng = random.Random(7)
        J = rotation_blocks(D, 0.9, angle=0.0)
        gs = make_gs(T, D, rng, mode=mode)
        exact = adjoint_exact(J, gs)
        approx = adjoint_neumann(J, gs, 4)
        tail = max(norm(sub(a, e)) for a, e in zip(approx, exact)) / max(norm(g) for g in gs)
        print(f"| {mode} | {err:.4f} | {cos:.4f} | {tail:.3f} |")

    print("\n## 6. Time-varying Jacobians J_t (W=4): effective decay is the product")
    print("| regime | mean ||J_t|| | rel err | cosine |")
    print("|---|---|---|---|")
    regimes = [
        ("constant rho=0.9", lambda rng: [rotation_blocks(D, 0.9, rng.uniform(0, 3)) for _ in range(T + 1)]),
        ("rho_t ~ U[0.5,0.99]", lambda rng: [rotation_blocks(D, rng.uniform(0.5, 0.99), rng.uniform(0, 3)) for _ in range(T + 1)]),
        ("rho_t ~ U[0.9,1.05] (some >1)", lambda rng: [rotation_blocks(D, rng.uniform(0.9, 1.05), rng.uniform(0, 3)) for _ in range(T + 1)]),
        ("rho_t = 1.02 constant", lambda rng: [rotation_blocks(D, 1.02, rng.uniform(0, 3)) for _ in range(T + 1)]),
    ]
    for name, make in regimes:
        errs, coss, norms = [], [], []
        for seed in SEEDS:
            rng = random.Random(2000 + seed)
            Js = make(rng)
            norms.append(sum(operator_norm(J, iters=60) for J in Js[:8]) / 8)
            gs = make_gs(T, D, rng)
            exact = adjoint_exact_timevarying(Js, gs)
            approx = adjoint_neumann_timevarying(Js, gs, 4)
            errs.append(rel_error(approx, exact))
            coss.append(cosine(approx, exact))
        print(f"| {name} | {sum(norms)/len(norms):.3f} | {sum(errs)/len(errs):.4f} | {sum(coss)/len(coss):.4f} |")

    print("\n## 7. Picard prefill: iterations to 1e-6 relative state error (T=1024)")
    print("| rho | iters | speedup vs sequential (width=T) | speedup (width=64) |")
    print("|---|---|---|---|")
    rng = random.Random(11)
    us = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(1024)]
    for rho in (0.5, 0.7, 0.9, 0.95, 0.99, 0.999):
        iters, _ = picard_iters_to_tol(rotation_blocks(8, rho), us, tol=1e-6)
        print(f"| {rho} | {iters} | {picard_speedup(1024, iters, 1024):.1f}x | {picard_speedup(1024, iters, 64):.2f}x |")

    print("\n## 8. Fixed-point bias when learning scalar decay (rho_true=0.9, T=128)")
    print("| noise | W | rho*_W | loss(rho*_W) | rho*_exact | min loss |")
    print("|---|---|---|---|---|---|")
    for noise in (0.0, 0.5, 1.0, 2.0):
        for W in (1, 2, 4, 8, 128):
            rho_w, loss_w, rho_e, loss_min = scalar_fixed_point(0.9, W=W, noise=noise)
            print(f"| {noise} | {W} | {rho_w:.4f} | {loss_w:.4f} | {rho_e:.3f} | {loss_min:.4f} |")

    print("\n## 9. Value of carrying state (hidden AR(1) driver, T=20000)")
    print("| rho | MSE stateless | MSE state | ratio | MSE state, obs noise 0.5 |")
    print("|---|---|---|---|---|")
    for rho in (0.3, 0.5, 0.7, 0.9, 0.99):
        mse0, mse1 = state_benefit(rho, T=20000, seed=3)
        _, mse1n = state_benefit(rho, T=20000, seed=3, obs_noise=0.5)
        print(f"| {rho} | {mse0:.3f} | {mse1:.3f} | {mse0/mse1:.2f}x | {mse1n:.3f} |")

    print("\n## 10. Inverting the paper's headline numbers")
    print(f"- PPL -10.5%..-12.4% = {ppl_reduction_to_nats(10.5):.3f}..{ppl_reduction_to_nats(12.4):.3f} nats/token CE gain.")
    print(f"- Neumann-4 >2x faster/step than Reverse-BPTT: Amdahl implies the sequential "
          f"backward fraction removed is > {invert_speedup(2.0):.0%} of step time; "
          f"1.7-1.9x end-to-end implies {invert_speedup(1.7):.0%}-{invert_speedup(1.9):.0%} of packed-run time.")
    print(f"- Picard prefill up to 20x: sequential fraction {invert_speedup(20.0):.0%}; at T=1024 "
          f"full width that needs <= {1024/20:.0f} Picard iterations, i.e. (table 7) rho roughly <= 0.75 "
          f"at tol 1e-6, or a looser tolerance / shorter prompt.")
    print(f"- 13% fewer FLOPs to match NoState loss while each step costs more: token-efficiency "
          f"gain must exceed per-step overhead; if a step costs c x NoState, tokens needed fall "
          f"to 0.87/c of NoState's (c=1.2 -> {0.87/1.2:.3f}, c=1.5 -> {0.87/1.5:.3f}).")
    print(f"- Neumann-4 matching exact validation loss is consistent (table 1) with an effective ||J|| around <=0.5 (rel err 6%, cosine 0.998) or with a larger truncation bias "
          f"that gradient noise / loss insensitivity swamps: at ||J||=0.7 rel err is already 24% "
          f"(cosine 0.971) and at 0.9 it is 65% (cosine 0.760), yet table 8 shows fixed-point "
          f"loss can stay within ~0.2% of optimum even then.")

    print(f"\n(total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
