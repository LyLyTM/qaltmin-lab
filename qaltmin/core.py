"""Exact small-model lab for programmable dual-block alternating minimization.

Inspired by the abstract of Li et al., arXiv:2612.36330 (abstract only).
This is NOT the authors' quantum circuit.  It is a classical, exact-rational
toy model of the *ideas* named in the abstract:

* an objective register selects one of several learning objectives,
* a numerical descriptor drives a shared conditional update across
  compatible objectives,
* updates are reversible / finite precision (b fractional bits), with
  workspace cleanup (uncomputation) modelled explicitly,
* gate counts compare a shared descriptor-driven circuit against
  independent per-objective branches under a stated toy counting model.

Everything is computed with fractions.Fraction; no floats except where a
function explicitly returns a float for display.
"""

from dataclasses import dataclass
from fractions import Fraction

F = Fraction


# ---------------------------------------------------------------- objectives

@dataclass(frozen=True)
class Objective:
    """f(u, v) = alpha * (r - u*v)**2 + beta*u**2 + gamma*v**2.

    The descriptor of this objective is the tuple (alpha, beta, gamma, r):
    every objective of this family shares the same conditional-update
    template, only the descriptor numbers change.
    """

    alpha: Fraction
    beta: Fraction
    gamma: Fraction
    r: Fraction
    name: str = ""

    def value(self, u, v):
        return self.alpha * (self.r - u * v) ** 2 + self.beta * u * u + self.gamma * v * v

    def descriptor(self):
        return (self.alpha, self.beta, self.gamma, self.r)

    def cond_u(self, v):
        """Exact minimiser of f over u with v fixed."""
        return self.alpha * self.r * v / (self.alpha * v * v + self.beta)

    def cond_v(self, u):
        """Exact minimiser of f over v with u fixed."""
        return self.alpha * self.r * u / (self.alpha * u * u + self.gamma)

    def gradient(self, u, v):
        du = -2 * self.alpha * v * (self.r - u * v) + 2 * self.beta * u
        dv = -2 * self.alpha * u * (self.r - u * v) + 2 * self.gamma * v
        return du, dv


def global_optimum_symmetric(obj):
    """Exact global minimum when beta == gamma (else None).

    With p = u*v, min beta*(u^2+v^2) subject to u*v = p is 2*beta*|p|,
    so f >= alpha*(r-p)^2 + 2*beta*|p|, minimised at
    p* = sign(r) * max(|r| - beta/alpha, 0).
    Returns (f_star, p_star).
    """
    if obj.beta != obj.gamma:
        return None
    shrink = obj.beta / obj.alpha
    if abs(obj.r) <= shrink:
        p = F(0)
    else:
        p = (abs(obj.r) - shrink) * (1 if obj.r > 0 else -1)
    return obj.alpha * (obj.r - p) ** 2 + 2 * obj.beta * abs(p), p


# ------------------------------------------------------------------ precision

def quantize(x, bits):
    """Round Fraction x to the nearest multiple of 2**-bits (half away from 0)."""
    scale = 2 ** bits
    y = x * scale
    if y >= 0:
        n = (y.numerator * 2 + y.denominator) // (2 * y.denominator)
    else:
        n = -(((-y).numerator * 2 + y.denominator) // (2 * y.denominator))
    return F(n, scale)


def is_dyadic(x):
    d = x.denominator
    return d & (d - 1) == 0


def min_bits_exact(x, cap=40):
    """Smallest b with quantize(x, b) == x, or None if x is not dyadic.

    A rational is representable with finitely many fractional bits iff its
    denominator (in lowest terms) is a power of two.  Any odd factor > 1 in
    the denominator makes exact representation impossible at *every* width.
    """
    if not is_dyadic(x):
        return None
    for b in range(cap + 1):
        if quantize(x, b) == x:
            return b
    return None


# ------------------------------------------------------- alternating minimising

def am_run(obj, u0, v0, rounds, bits=None):
    """Dual-block alternating minimisation.  Returns [(u, v), ...] including
    the initial point, so len == rounds + 1.  If bits is given, each
    conditional update is rounded to that many fractional bits.

    Exact (bits=None) trajectories are only feasible for a handful of
    rounds: each conditional update squares the denominator, so the
    bit-length of u and v roughly quadruples per round.  Finite precision
    is not an approximation choice here, it is what makes the iteration
    representable at all."""
    u, v = F(u0), F(v0)
    traj = [(u, v)]
    for _ in range(rounds):
        u = obj.cond_u(v)
        if bits is not None:
            u = quantize(u, bits)
        v = obj.cond_v(u)
        if bits is not None:
            v = quantize(v, bits)
        traj.append((u, v))
    return traj


def am_schedule(objectives, schedule, u0, v0, bits=None):
    """Objective-register model: schedule[t] is the objective index selected
    at round t.  The state (u, v) is carried across selections, exactly as a
    programmable circuit would carry its parameter registers."""
    u, v = F(u0), F(v0)
    traj = [(u, v)]
    for idx in schedule:
        obj = objectives[idx]
        u = obj.cond_u(v)
        if bits is not None:
            u = quantize(u, bits)
        v = obj.cond_v(u)
        if bits is not None:
            v = quantize(v, bits)
        traj.append((u, v))
    return traj


def quantized_cycle(obj, u0, v0, bits, max_steps=10000):
    """Iterate the b-bit quantised AM map from (u0, v0).

    The state space is finite, so the trajectory must eventually repeat.
    Returns (cycle, transient_length): cycle is the list of states in the
    eventual cycle (length 1 == a quantised fixed point).
    """
    seen = {}
    u, v = quantize(F(u0), bits), quantize(F(v0), bits)
    seq = []
    for step in range(max_steps):
        if (u, v) in seen:
            start = seen[(u, v)]
            return seq[start:], start
        seen[(u, v)] = step
        seq.append((u, v))
        u = quantize(obj.cond_u(v), bits)
        v = quantize(obj.cond_v(u), bits)
    raise RuntimeError("no cycle found within max_steps")


# ----------------------------------------------------------------- gate model

# Toy counting model (stated, not the authors'): one conditional-update
# sweep over an n x n rating matrix costs UPDATE_PER_ENTRY gates per entry
# per round; loading one objective descriptor into fixed slots costs
# DESCRIPTOR_GATES once (independent of the number of rounds); selecting an
# objective from the register costs SELECT_GATES per round.
UPDATE_PER_ENTRY = 25
DESCRIPTOR_GATES = 36
SELECT_GATES = 8


def gates_independent(n_objectives, rounds, n=8):
    """Each objective gets its own branch, run for `rounds` rounds."""
    return n_objectives * rounds * UPDATE_PER_ENTRY * n * n


def gates_shared(n_objectives, rounds, n=8):
    """One shared descriptor-driven update circuit + descriptor loads."""
    return (rounds * (UPDATE_PER_ENTRY * n * n + SELECT_GATES)
            + n_objectives * DESCRIPTOR_GATES)


def marginal_objective_cost(shared, rounds, n=8):
    """Extra gates for adding one more objective within fixed slots."""
    if shared:
        return DESCRIPTOR_GATES
    return rounds * UPDATE_PER_ENTRY * n * n


# ------------------------------------------------------------- slot collisions

def run_with_slots(objectives, slots, u0, v0, rounds, bits=24):
    """Only `slots` descriptor slots exist.  Objectives are assigned to
    slots round-robin; a slot keeps the descriptor of the first objective
    assigned to it, so colliding objectives are silently optimised with the
    wrong descriptor.  Returns list of (true_objective, final_value,
    optimal_value_or_None)."""
    slot_descriptor = {}
    effective = []
    for i, obj in enumerate(objectives):
        s = i % slots
        if s not in slot_descriptor:
            slot_descriptor[s] = obj
        d = slot_descriptor[s]
        effective.append(Objective(d.alpha, d.beta, d.gamma, obj.r, obj.name))
    out = []
    for obj, eff in zip(objectives, effective):
        u, v = am_run(eff, u0, v0, rounds, bits=bits)[-1]
        opt = global_optimum_symmetric(obj)
        out.append((obj, obj.value(u, v), opt[0] if opt else None))
    return out


# ------------------------------------------------------- incompatible objective

@dataclass(frozen=True)
class L1Objective:
    """f(u, v) = |r - u*v| + lam*(u^2 + v^2).

    Its conditional update is piecewise (soft-threshold / kink), NOT the
    rational template of Objective, so it cannot share the same descriptor
    slots exactly.  Exact conditional minimisers are found by enumerating
    the candidate set {kink, stationary points, 0} and scoring exactly.
    """

    lam: Fraction
    r: Fraction
    name: str = "l1"

    def value(self, u, v):
        return abs(self.r - u * v) + self.lam * (u * u + v * v)

    def _cond(self, fixed, over_u):
        cands = {F(0), fixed / (2 * self.lam), -fixed / (2 * self.lam)}
        if fixed != 0:
            cands.add(self.r / fixed)  # kink u*v = r
        best = None
        for c in cands:
            val = self.value(c, fixed) if over_u else self.value(fixed, c)
            if best is None or val < best[0]:
                best = (val, c)
        return best[1]

    def cond_u(self, v):
        return self._cond(v, True)

    def cond_v(self, u):
        return self._cond(u, False)


def am_run_generic(obj, u0, v0, rounds, bits=None):
    """AM for any object with cond_u/cond_v (exact or forced-template)."""
    u, v = F(u0), F(v0)
    traj = [(u, v)]
    for _ in range(rounds):
        u = obj.cond_u(v)
        if bits is not None:
            u = quantize(u, bits)
        v = obj.cond_v(u)
        if bits is not None:
            v = quantize(v, bits)
        traj.append((u, v))
    return traj


class ForcedQuadratic:
    """An L1 objective forced through the shared quadratic descriptor
    template: updates use Objective(alpha=1, beta=gamma=lam) arithmetic
    while the true objective being scored remains the L1 one."""

    def __init__(self, l1):
        self.l1 = l1
        self.template = Objective(F(1), l1.lam, l1.lam, l1.r)

    def cond_u(self, v):
        return self.template.cond_u(v)

    def cond_v(self, u):
        return self.template.cond_v(u)

    def value(self, u, v):
        return self.l1.value(u, v)


# ---------------------------------------------------------------- uncomputation

def am_run_workspace(obj, u0, v0, rounds, cleanup=True, residue_step=F(1, 64), bits=None):
    """Reversible-update toy model.  Each conditional update writes a
    workspace residue; with cleanup (uncomputation) the workspace returns
    to zero and the trajectory is the exact AM trajectory.  Without
    cleanup the residue accumulates and perturbs the effective descriptor
    (beta_eff = beta + residue), so later updates optimise a drifting
    objective.  Returns (trajectory, final_residue)."""
    u, v = F(u0), F(v0)
    residue = F(0)
    traj = [(u, v)]
    for _ in range(rounds):
        eff = Objective(obj.alpha, obj.beta + residue, obj.gamma + residue, obj.r)
        u = eff.cond_u(v)
        if bits is not None:
            u = quantize(u, bits)
        v = eff.cond_v(u)
        if bits is not None:
            v = quantize(v, bits)
        if not cleanup:
            residue += residue_step
        traj.append((u, v))
    return traj, residue
