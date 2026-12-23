"""8 exact tables for qaltmin-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from qaltmin.core import (
    ForcedQuadratic, L1Objective, Objective, am_run, am_run_generic,
    am_run_workspace, am_schedule, gates_independent, gates_shared,
    global_optimum_symmetric, marginal_objective_cost, min_bits_exact,
    quantize, quantized_cycle, run_with_slots,
)


def pct(x):
    return f"{float(x) * 100:.1f}%"


def table1_gates():
    print("== 1. Gate sharing (toy counting model, 8x8 matrix) ==")
    for rounds in (1, 4, 16):
        row = []
        for o in (2, 4, 8, 16, 32):
            red = 1 - F(gates_shared(o, rounds), gates_independent(o, rounds))
            row.append(f"O={o}:{pct(red)}")
        print(f"  rounds={rounds:2d}  " + "  ".join(row))
    print(f"  marginal 9th objective: shared={marginal_objective_cost(True, 1)}"
          f" gates at rounds=1 and {marginal_objective_cost(True, 16)} at rounds=16;"
          f" independent={marginal_objective_cost(False, 1)} -> "
          f"{marginal_objective_cost(False, 16)}")


def table2_bits():
    print("== 2. Exact conditional updates vs fractional bits ==")
    # census: beta in families, r, v on dyadic grid; cond_u exactness
    families = {
        "beta dyadic 1/2^k": [F(1, 2 ** k) for k in range(0, 7)],
        "beta odd denom 1/(2k+1)": [F(1, 2 * k + 1) for k in range(1, 8)],
        "beta k/10": [F(k, 10) for k in range(1, 10)],
    }
    vs = [F(k, 4) for k in range(-8, 9) if k != 0]
    for name, betas in families.items():
        total = exact_some = exact_9 = 0
        max_bits = 0
        for beta in betas:
            o = Objective(F(1), beta, beta, F(2))
            for v in vs:
                total += 1
                b = min_bits_exact(o.cond_u(v))
                if b is not None:
                    exact_some += 1
                    max_bits = max(max_bits, b)
                    if b <= 9:
                        exact_9 += 1
        print(f"  {name}: exact at some width {exact_some}/{total},"
              f" exact within 9 bits {exact_9}/{total}, max bits needed {max_bits}")
    o = Objective(F(1), F(1, 3), F(1, 3), F(2))
    print("  beta=1/3, v=1/2: cond_u =", o.cond_u(F(1, 2)),
          " quantize error by bits:",
          [f"b={b}:{float(abs(quantize(o.cond_u(F(1, 2)), b) - o.cond_u(F(1, 2)))):.2e}"
           for b in (2, 4, 6, 9, 12)])


def table3_convergence():
    print("== 3. AM convergence, saddle, oracle gap ==")
    for beta, r in [(F(1, 4), F(2)), (F(1, 64), F(4)), (F(2), F(1)), (F(1, 4), F(-3))]:
        o = Objective(F(1), beta, beta, r)
        f_star, p_star = global_optimum_symmetric(o)
        u, v = am_run(o, F(1), F(1), 60, bits=30)[-1]
        u0, v0 = am_run(o, F(0), F(0), 60, bits=30)[-1]
        traj = am_run(o, F(1), F(1), 200, bits=30)
        rounds = next((i for i, (a, b) in enumerate(traj)
                       if o.value(a, b) - f_star < F(1, 10 ** 6)), None)
        print(f"  beta={beta} r={r}: f*={float(f_star):.4f} p*={float(p_star):.4f}"
              f" AM gap={float(o.value(u, v) - f_star):.2e} rounds<1e-6:{rounds}"
              f" zero-init value={float(o.value(u0, v0)):.4f} (saddle)")


    o = Objective(F(1), F(1, 4), F(1, 4), F(2))
    u, v = F(1), F(1)
    bits_seq = []
    for _ in range(7):
        u = o.cond_u(v); v = o.cond_v(u)
        bits_seq.append(v.denominator.bit_length())
    print(f"  exact denominator bit-length of v by round: {bits_seq}"
          " (~x4 per round: exact AM is unrepresentable beyond ~8 rounds)")


def table4_quantized():
    print("== 4. Quantised AM: fixed points, cycles, non-stationary stall ==")
    for bits in (2, 3, 4, 6, 9):
        fixed = cycles = stall = total = 0
        max_cycle = 0
        gap_sum = F(0)
        for beta in (F(1, 16), F(1, 4), F(1)):
            for r in (F(1), F(2), F(4)):
                o = Objective(F(1), beta, beta, r)
                f_star, _ = global_optimum_symmetric(o)
                for u0 in (F(-2), F(-1, 2), F(1, 2), F(2)):
                    for v0 in (F(-2), F(1, 2), F(2)):
                        total += 1
                        cycle, _ = quantized_cycle(o, u0, v0, bits)
                        max_cycle = max(max_cycle, len(cycle))
                        if len(cycle) == 1:
                            fixed += 1
                            u, v = cycle[0]
                            gap_sum += o.value(u, v) - f_star
                            gu, gv = o.gradient(u, v)
                            if gu != 0 or gv != 0:
                                stall += 1
                        else:
                            cycles += 1
        print(f"  bits={bits}: fixed {fixed}/{total}, true cycles {cycles}/{total}"
              f" (max len {max_cycle}), non-stationary fixed {stall},"
              f" mean gap at fixed {float(gap_sum / max(fixed,1)):.2e}")


def table5_switching():
    print("== 5. Objective-register switching schedules ==")
    objs = [Objective(F(1), F(1, 64), F(1, 64), F(4), "weak-penalty"),
            Objective(F(1), F(4), F(4), F(4), "strong-penalty"),
            Objective(F(1), F(1, 4), F(1, 4), F(-2), "negative-target")]
    schedules = {
        "fixed weak": [0] * 30,
        "fixed strong": [1] * 30,
        "alternate weak/strong": [0, 1] * 15,
        "weak then strong": [0] * 15 + [1] * 15,
        "strong then weak": [1] * 15 + [0] * 15,
        "cycle all three": [0, 1, 2] * 10,
    }
    for name, sched in schedules.items():
        u, v = am_schedule(objs, sched, F(1), F(1), bits=24)[-1]
        vals = "  ".join(f"{o.name}={float(o.value(u, v)):.3f}" for o in objs)
        print(f"  {name:24s} end=({float(u):.3f},{float(v):.3f})  {vals}")


def table6_slots():
    print("== 6. Descriptor-slot capacity: collisions optimise the wrong objective ==")
    objs = [Objective(F(1), F(1, 2 ** k), F(1, 2 ** k), F(4), f"beta=1/{2**k}")
            for k in range(0, 8)]
    own = []
    for o in objs:  # same rounds/precision with its own descriptor
        u, v = am_run(o, F(1), F(1), 80, bits=24)[-1]
        own.append(o.value(u, v))
    for slots in (1, 2, 4, 8):
        results = run_with_slots(objs, slots, F(1), F(1), 80)
        gaps = [val - own[i] for i, (_, val, _) in enumerate(results)]
        hurt = sum(1 for g in gaps if g > F(1, 1000))
        print(f"  slots={slots}: objectives hurt {hurt}/8,"
              f" mean gap {float(sum(gaps) / 8):.4f}, max gap {float(max(gaps)):.4f}")


def table7_incompatible():
    print("== 7. Incompatible objective forced through quadratic descriptor ==")
    for lam in (F(1, 16), F(1, 4), F(1)):
        for r in (F(1), F(2), F(4)):
            l1 = L1Objective(lam, r)
            exact = am_run_generic(l1, F(1), F(1), 40, bits=24)[-1]
            forced = am_run_generic(ForcedQuadratic(l1), F(1), F(1), 40, bits=24)[-1]
            print(f"  lam={lam} r={r}: exact L1 value {float(l1.value(*exact)):.4f}"
                  f" forced-quadratic {float(l1.value(*forced)):.4f}"
                  f" gap {float(l1.value(*forced) - l1.value(*exact)):.4f}")


def table8_uncompute():
    print("== 8. Workspace cleanup (uncomputation) vs residue drift ==")
    o = Objective(F(1), F(1, 4), F(1, 4), F(2))
    f_star, _ = global_optimum_symmetric(o)
    for rounds in (5, 10, 20, 40):
        traj_c, res_c = am_run_workspace(o, F(1), F(1), rounds, cleanup=True, bits=24)
        traj_n, res_n = am_run_workspace(o, F(1), F(1), rounds, cleanup=False, bits=24)
        print(f"  rounds={rounds:2d}: cleanup residue={res_c} gap="
              f"{float(o.value(*traj_c[-1]) - f_star):.2e};  no-cleanup residue="
              f"{float(res_n):.3f} gap={float(o.value(*traj_n[-1]) - f_star):.4f}")


if __name__ == "__main__":
    table1_gates()
    table2_bits()
    table3_convergence()
    table4_quantized()
    table5_switching()
    table6_slots()
    table7_incompatible()
    table8_uncompute()
