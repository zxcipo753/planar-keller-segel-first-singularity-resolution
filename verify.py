#!/usr/bin/env python3
"""Finite checks for the planar Keller–Segel manuscript (Python 3.8+, SymPy).

Symbolic identities use SymPy. In the two-pole calculation Decimal
arithmetic proposes trial coefficients. Integer and Fraction arithmetic
then bound both trial energies with directed error allowances. No input
files are read. These computations do not certify the analytic arguments.
"""

from decimal import Decimal as Dec
from decimal import localcontext
from fractions import Fraction as Q
from functools import lru_cache
from math import comb as C
from math import factorial as fac

import sympy as sp

# Newtonian identities, equations (N.1)–(N.67) and Appendix A.
pi = sp.pi
rat = sp.Rational
mc = 8 * pi
checks = []
totals = []


def equal(name, expression, expected=0):
    difference = sp.simplify(expression - expected)
    if difference != 0:
        raise ArithmeticError(f"{name} failed, difference {difference}")
    checks.append(name)


def positive(name, expression):
    if sp.factor(expression).is_positive is not True:
        raise ArithmeticError(f"{name} failed for {expression}")
    checks.append(name)


def section(name):
    print(f"PASS  {name}  ({len(checks)} checks)")
    totals.append(len(checks))
    checks.clear()


def laplacian_radial(f, r):
    return sp.diff(f, r, 2) + sp.diff(f, r) / r


def virial(m):
    return 4 * m - m**2 / (2 * pi)


def symmetrization():
    x, y, X, Y, p, q, P, Q = sp.symbols("x y X Y p q P Q", real=True)
    dx, dy = x - X, y - Y
    sq = dx**2 + dy**2
    unsym = -(dx * p + dy * q) / (2 * pi * sq)
    swap = (dx * P + dy * Q) / (2 * pi * sq)
    theta = (dx * (p - P) + dy * (q - Q)) / sq
    equal("pair interchange", (unsym + swap) / 2, -theta / (4 * pi))
    theta_quad = theta.subs({p: 2 * x, P: 2 * X, q: 2 * y, Q: 2 * Y})
    equal("quadratic pair kernel", theta_quad, 2)
    m, delta = sp.symbols("m delta", positive=True)
    equal("virial", 4 * m - theta_quad * m**2 / (4 * pi), virial(m))
    equal("virial roots", virial(m), m * (mc - m) / (2 * pi))
    positive("finite horizon sign", -virial(mc + delta))
    r = sp.symbols("r", positive=True)
    equal("degree of K", r * (-r * dx) / (2 * pi * r**2 * sq), -dx / (2 * pi * sq))
    equal("critical mass", virial(mc))
    section("field, pair counting and critical virial")


def transported_bump():
    g, r, R, w = sp.symbols("g r R w", positive=True)
    psi = sp.exp(-1 / g)
    equal("composition gradient", sp.diff(psi, g) / psi, 1 / g**2)
    equal("composition Hessian", sp.diff(psi, g, 2) / psi, 1 / g**4 - 2 / g**3)
    a, b = R, R + w
    disk = a * a - r * r
    ann = (r * r - a * a) * (b * b - r * r)
    for label, f, edge in (("disk", disk, a), ("inner", ann, a), ("outer", ann, b)):
        equal(label + " zero", f.subs(r, edge))
        # After multiplication by g^4 the drift and lower order terms vanish
        # at the edge. The remaining coefficient is the squared derivative.
        coefficient = (1 - 2 * f) * sp.diff(f, r) ** 2 + f**2 * laplacian_radial(f, r)
        positive(label + " leading term", coefficient.subs(r, edge))
    section("disk and annulus tests")


def tail():
    m, a, h, d, C = sp.symbols("m a h d C", positive=True)
    x, y, z = sp.symbols("x y z", real=True)
    # The inner and outer radii in (N.13) are 1/4 and 2.
    c = 2 * rat(1, 4) / (2 - rat(1, 4))
    equal("cross-pair bound", c, rat(2, 7))
    equal(
        "slack at radii", c * (y - x) - 2 * x, c * (y - 2) + (2 + c) * (rat(1, 4) - x)
    )
    equal(
        "Cauchy determinant",
        (x * x + y * y) * (1 + z * z) - (x + y * z) ** 2,
        (x * z - y) ** 2,
    )
    inner = virial(m) - 2 * c * m * h / (4 * pi)
    target = m * (a + (1 - c) * h) / (2 * pi)
    equal("critical splitting", inner - target, m * (mc - m - a - h) / (2 * pi))
    positive(
        "coefficient above one at m >= 4 pi", (4 * pi + d) * (1 - c) / (2 * pi) - 1
    )
    # With positive slack L in (N.15), R^2 H = C I - L and G = I + R^2 H.
    I, L = sp.symbols("I L", positive=True)
    RH = C * I - L
    G = I + RH
    beta = 2 / (1 + C)
    equal("differential estimate slack", (2 - beta) * G - 2 * RH, 2 * L / (1 + C))
    positive("power tail exponent", beta)
    positive("moment growth exponent", 2 - beta)
    r = sp.symbols("r", positive=True)
    equal(
        "logarithmic weight primitive",
        sp.diff(-(r ** (-beta)) / beta, r),
        r ** (-beta - 1),
    )
    section("critical exterior gain and power tail")


def energy():
    u, e, m, r = sp.symbols("u e m r", positive=True)
    P = (u + e) * sp.log(u + e) - e * sp.log(e)
    G = u - e * sp.log(1 + u / e)
    equal("regularized entropy", sp.diff(P, u, 2), 1 / (u + e))
    equal("drift primitive", sp.diff(G, u), u * sp.diff(P, u, 2))
    equal("entropy endpoint", sp.limit(P, e, 0, dir="+"), u * sp.log(u))
    ell = sp.log(r**2 + e**2) / 2
    lap = laplacian_radial(ell, r)
    equal("regularized Laplacian", lap, 2 * e**2 / (r**2 + e**2) ** 2)
    enclosed = 2 * pi * r**2 / (r**2 + e**2)
    equal("kernel radial integral", sp.diff(enclosed, r), 2 * pi * r * lap)
    equal("kernel primitive at zero", enclosed.subs(r, 0))
    equal("kernel total mass", sp.limit(enclosed, r, sp.oo), 2 * pi)
    equal(
        "entropy and interaction homogeneity", 2 * m - m * m / (4 * pi), virial(m) / 2
    )
    equal("energy at critical scaling", 2 * mc - mc**2 / (4 * pi))
    v, b = sp.symbols("v b", real=True)
    equal(
        "square for one component",
        -(v**2) / u + 2 * v * b - u * b * b,
        -u * (v / u - b) ** 2,
    )
    equal(
        "space-time dissipation scaling",
        r**2 * u * (r * v) ** 2 / r**2 / r**2,
        u * v**2,
    )
    section("free energy and dissipation")


def stationary():
    z, r, lam = sp.symbols("z r lam", positive=True)
    v = sp.Function("v")(z)
    # Formal z-derivatives, with v_zbar = -exp(v)/4.
    mixed = -sp.exp(v) / 4
    equal("holomorphic stress", sp.diff(mixed, z) - sp.diff(v, z) * mixed)
    q = sp.exp(-v / 2)
    equal(
        "linearized stress equation",
        sp.diff(q, z, 2) / q,
        -(sp.diff(v, z, 2) - sp.diff(v, z) ** 2 / 2) / 2,
    )
    U = 8 * lam**2 / (lam**2 + r**2) ** 2
    V = -2 * sp.log(lam**2 + r**2)
    equal("elliptic profile", -laplacian_radial(V, r), U)
    equal("zero flux", sp.diff(U, r), U * sp.diff(V, r))
    mass = mc * r**2 / (lam**2 + r**2)
    equal("radial field", sp.diff(V, r), -mass / (2 * pi * r))
    equal("mass primitive", sp.diff(mass, r), 2 * pi * r * U)
    equal("origin mass", mass.subs(r, 0))
    equal("total mass", sp.limit(mass, r, sp.oo), mc)
    equal("capture fraction", mass.subs(r, z * lam) / mc, z**2 / (1 + z**2))
    moment = mc * lam**2 * (sp.log(1 + r**2 / lam**2) + lam**2 / (lam**2 + r**2) - 1)
    equal("second moment primitive", sp.diff(moment, r), 2 * pi * r**3 * U)
    equal("origin moment", moment.subs(r, 0))
    equal(
        "logarithmic divergence",
        sp.limit(moment / sp.log(r), r, sp.oo),
        2 * mc * lam**2,
    )
    equal("peak normalization", U.subs({r: 0, lam: sp.sqrt(8)}), 1)
    h = sp.symbols("h", positive=True)
    equal(
        "normalized bubble back in physical units",
        U.subs({r: r / h, lam: sp.sqrt(8)}) / h**2,
        U.subs(lam, sp.sqrt(8) * h),
    )
    section("Liouville identity, profile, capture and divergent moment")


def two_scales():
    # Only synthetic profiles at one slice. These are not proposed solutions.
    n, R = sp.symbols("n R", positive=True)
    d = 1 / n
    sep = 4 * d  # Parabolic positions -2 and +2. A slice example only.
    l1, l2 = d**2, d**4
    equal("larger scale vs distance", sp.limit(l1 / sep, n, sp.oo))
    equal("unequal scales", sp.limit(l2 / l1, n, sp.oo))
    for i, (own, other) in enumerate(((l1, l2), (l2, l1)), start=1):
        equal(f"rescaled parabolic radius {i}", sp.limit(own / d, n, sp.oo))
        equal(
            f"core {i} reciprocal future length",
            sp.limit((own / sp.sqrt(8)) ** 2 / d**2, n, sp.oo),
        )
        # On the R*own disk, the other center is >= sep-R*own away for n large.
        leak = (
            pi * (R * own) ** 2 * 8 * other**2 / (other**2 + (sep - R * own) ** 2) ** 2
        )
        equal(f"other profile on disk {i}", sp.limit(leak, n, sp.oo))
    equal("uncovered mass for the pair", sp.limit(2 * mc / (1 + R**2), R, sp.oo))
    section("two model profiles with coalescing centers and unequal scales")


def cutoff_and_peak():
    R, gamma, tail, time, H = sp.symbols("R gamma tail time H", positive=True)
    x, y = sp.symbols("x y", real=True)
    equal("superscaled localized moment", sp.limit((x * x + y * y) / R**2, R, sp.oo))
    equal("two tail errors with quarter budgets", -gamma + 2 * gamma / 4, -gamma / 2)
    equal("cutoff time error at diffusive time", (time * R**2) / R**2, time)
    positive("strict contradiction margin at half budget", gamma * time / 2)
    positive("initial atom forward obstruction", -virial(mc + tail))
    equal("critical persistence virial", virial(mc))
    Q = 8 * H**2 / (H**2 + x**2 + y**2) ** 2
    equal("peak height and width", Q.subs({x: 0, y: 0}) * H**2, 8)
    Hess = sp.hessian(Q, (x, y)).subs({x: 0, y: 0})
    for i in range(2):
        for j in range(2):
            equal(f"peak Hessian {i}{j}", Hess[i, j], -32 / H**4 if i == j else 0)
    # Dilation term in (N.26) in divergence form.
    W = sp.Function("W")(x, y)
    equal(
        "dilation divergence",
        -(sp.diff(x * W, x) + sp.diff(y * W, y)) / 2,
        -W - (x * sp.diff(W, x) + y * sp.diff(W, y)) / 2,
    )
    section("cutoff budgets, initial sign, peak Hessian and similarity drift")


def geometry():
    x, y, a, b = sp.symbols("x y a b", real=True)
    D = (x - a) ** 2 + (y - b) ** 2
    G = (x * x + y * y + a * a + b * b) / 4 - 2 * sp.log(D)
    equal("point gradient x", sp.diff(G, x), x / 2 - 4 * (x - a) / D)
    equal("point gradient y", sp.diff(G, y), y / 2 - 4 * (y - b) / D)
    equal("translation cancellation", sp.diff(G, x) + sp.diff(G, a), (x + a) / 2)
    equal(
        "one unordered pair in the inertia",
        sum(d * sp.diff(G, d) for d in (x, y, a, b)),
        (x * x + y * y + a * a + b * b) / 2 - 4,
    )
    n, r = sp.symbols("n r", positive=True)
    equal("configuration inertia by dilation", -virial(mc * n) / mc, 4 * n * (n - 1))
    c = sp.symbols("cosine", real=True)
    radial = (r - r * c) / (2 * r * r * (1 - c))
    equal("polygon radial contribution", radial, 1 / (2 * r))
    equal(
        "equilibrium radius equation",
        2 * r * (r / 2 - 4 * (n - 1) * radial),
        r * r - 4 * (n - 1),
    )
    equal("pair radius", 4 * (2 - 1), 2**2)
    equal("pair balance", sp.diff(G, x).subs({x: 2, a: -2, y: 0, b: 0}))
    # Exhaust the finite orbit-count test over a sample. The general proof is analytic.
    for k in (2, 3, 4, 5, 7, 8, 12, 17, 29, 101):
        possibilities = {
            (k * central + fixed, k * off)
            for central in (0, 1)
            for fixed in (0, 1)
            for off in (0, 1)
            if 1 <= k * (central + off) + fixed <= k
        }
        if possibilities != {(1, 0), (k, 0), (0, k)}:
            raise ArithmeticError(f"orbit count failed for n={k}")
        checks.append(f"orbit counts n={k}")
    section("point dynamics, polygon balance and sample orbit counts")


def lap6(f, r):
    return sp.diff(f, r, 2) + 5 * sp.diff(f, r) / r


def barriers():
    r, t, b, H = sp.symbols("r t b H", positive=True)
    p = sp.symbols("p", positive=True)
    equal(
        "singular radial drift",
        laplacian_radial(r ** (-p), r) + 4 * sp.diff(r ** (-p), r) / r,
        lap6(r ** (-p), r),
    )
    equal("six-dimensional power", -lap6(r ** (-p), r), p * (4 - p) * r ** (-p - 2))
    equal(
        "preliminary margin", -lap6(r ** (-rat(7, 2)), r) * r ** rat(11, 2), rat(7, 4)
    )
    equal("boundary balance", b ** rat(3, 4) * sp.sqrt(b) ** (-rat(7, 2)), 1 / b)
    equal(
        "improved comparison",
        -lap6(b * r ** (-4) * (1 + H * r - H * sp.sqrt(b) / r), r) * r**6 / b,
        3 * H * r + 5 * H * sp.sqrt(b) / r,
    )
    equal("sharp boundary balance", b * sp.sqrt(b) ** (-4), 1 / b)
    transient = (r * r + t) ** (-rat(3, 2))
    equal(
        "removability margin",
        (sp.diff(transient, t) - lap6(transient, r)) * (r * r + t) ** rat(7, 2),
        rat(3, 2) * r * r + rat(33, 2) * t,
    )
    positive("strict decay on annulus", 1 - rat(1, 4))
    positive("first-pass decay on annulus", 1 - rat(3, 4) * rat(1, 4))
    # Exact radial heat evolution of r^{-4} at positive time.
    T = r ** (-4) * (1 - (1 + r * r / (4 * t)) * sp.exp(-r * r / (4 * t)))
    equal("explicit transient", sp.diff(T, t), lap6(T, r))
    equal("transient initial trace", sp.limit(T, t, 0, dir="+"), r ** (-4))
    equal("transient at zero", sp.limit(T, r, 0, dir="+"), 1 / (32 * t * t))
    section("critical annular barriers and transients")


def moving_moments():
    x, y, a, h = sp.symbols("x y a h", real=True)
    r2 = x * x + y * y
    Q = a * (x * x - y * y) + 2 * h * x * y
    f = r2 * Q

    def lap(g):
        return sp.diff(g, x, 2) + sp.diff(g, y, 2)

    equal("harmonic quadratic", lap(Q))
    equal("trace-free correction", lap(f), 12 * Q)
    equal("quartic pair at zero", (x * sp.diff(f, x) + y * sp.diff(f, y)) / r2, 4 * Q)
    equal("critical angular coefficient", 12 - 2 * mc / pi, -4)
    equal("radial fourth moment", lap(r2**2), 16 * r2)
    equal("critical quartic cancellation", 16 - 2 * mc / pi)
    e, A, I = sp.symbols("e A I", real=True)
    equal("virial derivative", virial(mc + e), -4 * e - e**2 / (2 * pi))
    equal("angular elimination", I - 4 * e + 2 * A + (-4 * A) / 2, I - 4 * e)
    equal("forbidden extended variance", 4 * e - 4 * e * 2, -4 * e)
    r, r0, R, b, q = sp.symbols("r r0 R b q", positive=True)
    M = sp.Function("M")(r)
    Ur = 2 * r * (mc - M)
    equal(
        "moving primitive operator",
        virial(M) - 2 * r * sp.diff(M, r) - sp.diff(Ur, r) - Ur / r,
        -((mc - M) ** 2) / (2 * pi),
    )
    U = mc * b * q * sp.log(1 + r**2 / (b * q))
    equal(
        "bubble primitive", sp.diff(U, r), 2 * r * (mc - mc * r * r / (b * q + r * r))
    )
    equal(
        "primitive in inner units",
        U.subs(r, R * sp.sqrt(b)) / b,
        mc * q * sp.log(1 + R * R / q),
    )
    equal("zero-amplitude limit", sp.limit(U, q, 0, dir="+"))
    equal("matching coefficient", sp.limit(U / (2 * b * sp.log(r)), r, sp.oo), mc * q)
    harmonic = sp.log(r / r0) / sp.log(R / r0)
    torsion = (r0 * r0 - r * r + (R * R - r0 * r0) * harmonic) / 4
    equal("annulus harmonic function", laplacian_radial(harmonic, r))
    equal("Poisson barrier", laplacian_radial(torsion, r), -1)
    equal("inner trace", torsion.subs(r, r0))
    equal("outer trace", torsion.subs(r, R))
    equal("first singular forcing", -laplacian_radial(R - r, r), 1 / r)
    equal("second singular forcing", -laplacian_radial(1 / r0 - 1 / r, r), 1 / r**3)
    section("moving moments, angular cancellation, matching and continuation")


def flux_and_rate():
    r, n, t = sp.symbols("r n t", positive=True)

    def model(g, m):  # Exact for one center. Leading radial far field otherwise.
        return laplacian_radial(g, r) - (r / 2 - 4 * m / r) * sp.diff(g, r) - g

    equal("far field r^-2", model(r ** (-2), n), (4 - 8 * n) / r**4)
    equal("far field r^-4", model(r ** (-4), n), 1 / r**4 + (16 - 16 * n) / r**6)
    W = 8 / r**4 + 2 / r**2
    equal("scalar exterior solution", model(W, 1))
    equal(
        "scalar conserved flux",
        2 * pi * r * (sp.diff(W, r) - (r / 2 - 4 / r) * W),
        -2 * pi,
    )
    chi = sp.Function("chi")(r)
    equal(
        "inner flux primitive",
        sp.diff(r * sp.diff(chi, r) - 4 * chi, r),
        r * sp.diff(chi, r, 2) - 3 * sp.diff(chi, r),
    )
    equal("inner flux coefficient", 2 * pi * 4, mc)
    equal("one-core squared log constant", 2 * (2 * pi) / mc, rat(1, 2))
    ell, L, E, Z = sp.symbols("ell L E Z", positive=True)
    equal(
        "log derivative",
        2 * Z * (-(-4 * ell * E / (mc * L)) / E),
        8 * ell * Z / (mc * L),
    )
    equal("scale vs squared scale", 8 * ell / mc / 4, 2 * ell / mc)
    off, loss = sp.symbols("off loss", positive=True)
    F = sp.Matrix([[-loss - off, off], [off, -loss - off]])
    v = sp.Matrix([rat(1, 2), rat(1, 2)])
    equal("reflected positive eigenvector", (F * v + loss * v).norm() ** 2)
    equal("pair eigenvalue gap", F.trace() + 2 * loss, -2 * off)
    z = sp.symbols("z", positive=True)
    a, h = sp.symbols("a h", positive=True)
    equal("gradient-length slack", a * a / (a + h) - (a - h), h * h / (a + h))
    # Both cones of the asymmetric envelope at an earlier contact.
    dt = sp.symbols("dt", nonnegative=True)
    excess = sp.exp(2 * z) * sp.exp(-2 * (z + dt))
    equal("earlier contact to later tail", excess, sp.exp(-2 * dt))
    positive("strict Harnack tail budget", 2 - rat(1, 4))
    scale_gamma = sp.sqrt(2 * ell / mc)
    equal("mass clock coefficient", 4 * ell / (2 * mc * scale_gamma), scale_gamma)
    equal(
        "slow squared width change",
        sp.limit(sp.sqrt(t + h * sp.sqrt(t)) - sp.sqrt(t), t, sp.oo),
        h / 2,
    )
    section("exterior flux, signs and rate factors")


def terminal_trace():
    r, n, eps = sp.symbols("r n eps", positive=True)
    N = n + 1
    exterior = -laplacian_radial(r ** (-3), r) - 4 * N * sp.diff(r ** (-3), r) / r
    equal("outer terminal singular barrier", exterior, 3 * (4 * N - 3) / r**5)
    positive("all multiplicities terminal margin", 3 * (4 * N - 3))
    equal("simple terminal margin", exterior.subs(n, 0) * r**5, 3)
    positive("terminal time-exponent slack", rat(3, 2) - (1 + rat(1, 4)))
    equal(
        "scalar terminal density",
        sp.limit(r**2 * (8 * r ** (-4) + 2 * r ** (-2)), r, sp.oo),
        2,
    )
    a, v, d = sp.symbols("A v d", positive=True)
    ell = 2 * pi
    angular = 2 * pi * 2 * a / (d * d)
    equal("scalar trace angular coefficient", d * d * angular / a, 2 * ell)
    equal("width from the trace", d**4 * angular / (2 * ell), d**2 * a)
    k = sp.symbols("k", integer=True, positive=True)
    # The cutoff and time budgets in Section 15.2.
    gamma = -virial(mc + eps)
    positive(
        "negative right derivative at each initial vertex", -virial((k * mc + eps) / k)
    )
    positive(
        "finite localized lifespan slack",
        gamma * (8 * (mc + eps) / gamma + 1) / 2 - 4 * (mc + eps),
    )
    equal(
        "trace normalization with general fraction",
        v * d**4 * (2 * eps * a / d**2) / (2 * eps),
        v * d**2 * a,
    )
    section("terminal density, trace normalization and multiplicity budgets")


def pair_flux():
    """Unit singular coefficients, the angular mean, and the finite part."""
    r, ell = sp.symbols("r ell", positive=True)
    c = sp.symbols("c", real=True)  # cosine of the polar angle about P_+
    gamma = ell / (4 * pi)
    out = -ell / 8
    equal("flux in the mean equation", out / (2 * pi), -gamma / 4)
    equal("energy from the two holes", -2 * out, pi * gamma)
    equal("relative error at an inner circle", r**3 * r ** (-4) * r**2 * r, r**2)
    equal(
        "power barrier at a pole",
        laplacian_radial(r**3, r) - 4 * sp.diff(r**3, r) / r,
        -3 * r,
    )

    # The other pole is at distance four from the origin of this chart.
    other_sq = 16 + 8 * c * r + r * r
    weight = 256 * sp.exp(r * c + r * r / 4) / (r**4 * other_sq**2)
    b = c + r / 2 - 4 * (4 * c + r) / other_sq
    equal("normalization of the weight", sp.limit(r**4 * weight, r, 0), 1)
    equal("regular radial drift", sp.diff(weight, r) / weight + 4 / r, b)
    C2, C3, C4 = (sp.chebyshevt(k, c) for k in (2, 3, 4))
    a = (2 + C2) / 8
    expansion = 2 * a * r - C3 * r**2 / 16 + C4 * r**3 / 64
    equal(
        "drift expansion through the cubic", sp.series(b, r, 0, 4).removeO(), expansion
    )
    equal(
        "weight through the quadratic",
        sp.series(r**4 * weight, r, 0, 3).removeO(),
        1 + a * r * r,
    )

    # Average monomials in cos(theta) by the constant Fourier coefficient.
    def mean(poly):
        return sum(
            coef * sp.binomial(k, k // 2) / 2**k
            for (k,), coef in sp.Poly(poly, c).terms()
            if k % 2 == 0
        )

    equal("second-order angular mean", mean(a), rat(1, 4))
    equal("cubic harmonic mean", mean(C3))
    equal("quartic harmonic mean", mean(C4))
    equal("mixed angular term", mean(2 * a**2), rat(9, 64))
    equal("printed angular polynomial", mean((3 + 4 * C2 + C4) / 128), rat(3, 128))
    mean_rhs = -gamma * r**3 / 4 + mean(expansion * (1 + a * r * r))
    primitive = 1 + sp.integrate(sp.series(mean_rhs, r, 0, 4).removeO(), (r, 0, r))
    finite_part = sp.expand(primitive).coeff(r, 4)
    equal("coefficient at order two", sp.expand(primitive).coeff(r, 2), rat(1, 4))
    equal("finite part of the angular mean", finite_part, rat(9, 256) - gamma / 16)
    A = finite_part - rat(3, 128)
    equal("regular part and squared log constant", rat(3, 16) - 16 * A, gamma)
    equal("lower endpoint for the regular part", A.subs(ell, 2 * pi), -rat(5, 256))
    equal("zero regular part", A.subs(ell, 3 * pi / 4))
    section("two-pole flux, angular expansion and regular part")


def pair_energy():
    """Circle and ray integrals used in the two bounds for Gamma."""
    z, t, r, c = sp.symbols("z t r c", positive=True)

    # Apply (1+z*d/dz) twice to the geometric series.
    def count(f):
        return sp.factor(f + z * sp.diff(f, z))

    coeffs = count(count(1 / (1 - z)))
    equal("squared Fourier coefficients", coeffs, (1 + z) / (1 - z) ** 3)
    avg = t ** (-4) * coeffs.subs(z, 1 / t**2)
    equal("mean of the algebraic weight", avg, (t**2 + 1) / (t**2 - 1) ** 3)
    remainder = (7 * t**2 - 1) / (t * (t**2 + 1))
    equal("reciprocal weight division", 1 / (t * avg), t**3 - 4 * t + remainder)
    positive("strict excess in the circle bound", remainder.subs(t, 1 + z))
    equal(
        "polynomial integral",
        sp.integrate(sp.exp(1 - t) * (t**3 - 4 * t) / 2, (t, 1, sp.oo)),
        4,
    )
    equal("circle threshold", sp.Integer(2) / 4, rat(1, 2))

    f = 1 + c * r / 2 + r**2 / 16
    J_integrand = r**3 * sp.exp(-r * r / 4 - c * r) * f**2
    rho = 256 * sp.exp(r * c + r**2 / 4) / (r**4 * (16 + 8 * c * r + r * r) ** 2)
    equal("ray reciprocal", J_integrand * r * rho, 1)
    equal(
        "decrease of the ray integrand",
        -sp.diff(J_integrand, c),
        r**4 * sp.exp(-r * r / 4 - c * r) * f * (f - 1),
    )
    k = sp.symbols("k", integer=True, positive=True)
    w = sp.exp(-r * r / 4 - c * r)
    equal(
        "primitive for Gaussian recurrence",
        2 * sp.diff(r ** (k - 1) * w, r) / w,
        2 * (k - 1) * r ** (k - 2) - r**k - 2 * c * r ** (k - 1),
    )
    m = sp.symbols("M0", positive=True)
    M = [m, 2 - 2 * c * m]
    for j in range(2, 8):
        M.append(sp.expand(2 * (j - 1) * M[j - 2] - 2 * c * M[j - 1]))
    J = sum(coef * M[j] for (j,), coef in sp.Poly(r**3 * f**2, r).terms())
    equal("ray at pi/2", J.subs(c, 0), 19)
    middle = J.subs(c, rat(1, 2))
    equal("ray at pi/3", middle, rat(1805, 128) - rat(1135, 256) * m)
    positive("middle sector slack for M0 > 3/4", 11 - middle.subs(m, rat(3, 4) + z))
    inner = J.subs(c, sp.sqrt(3) / 2)
    equal("ray at pi/6", inner, rat(815, 128) - 177 * sp.sqrt(3) * m / 256)
    positive("inner sector slack", rat(13, 2) - inner)
    bound = 4 * rat(1, 6) * (rat(2, 13) + rat(1, 11) + rat(1, 19))
    equal("reflected sectors", bound, rat(1616, 8151))
    positive("strict lower comparison", bound - rat(3, 16))
    positive("nonempty interval", rat(1, 2) - bound)
    section("two-pole energy, Fourier sum, Gaussian recurrence and sector bounds")


# Signal estimates, diagonal interaction, configurations and energy trials.
def check(p, msg):
    if not p:
        raise AssertionError(msg)


# Non-rational inputs. L = log 2, e, and S = integral of sgn(t-1)e^-t/(t+1).
# Sign changes at 1. Truncate at t=511 and put v=t+1. Integrate the
# Taylor polynomial of exp(-v) against dv/v. The endpoint logs are 7 L.
e0 = sum(Q(1, fac(j)) for j in range(161))
de = Q(2, fac(161))
L0 = sum(Q(2, (2 * j + 1) * 3 ** (2 * j + 1)) for j in range(170))
dL = Q(3, 3**341)
S0 = 7 * L0 + sum(
    Q((-1) ** j * (512**j - 2 * 2**j + 1), j * fac(j)) for j in range(1, 2101)
)
dS = 7 * dL + Q(512**2101, 2101 * fac(2101))
signed_moment = S0 * e0
err = (e0 + de) * dS + abs(S0) * de + Q(1, 1) / e0**511
# Every moment is a linear combination of 1, 1/e, S.
# Keep the numerators in units of 10^-150. The propagating moment
# errors are handled in a separate pass through the squared residuals.
U = 10**150
inv = U // e0
sn = signed_moment * U // 1


@lru_cache(maxsize=None)
def base(k):
    # int sgn(t-1) (t+1)^k e^-t
    if k >= 0:
        return sum(
            C(k, i)
            * (2 * sum(fac(i) // fac(j) for j in range(i + 1)) * inv - fac(i) * U)
            for i in range(k + 1)
        )
    if k == -1:
        return sn
    if k == -2:
        return inv - U - sn
    if k == -3:
        return (inv - 2 * U - 2 * base(-2)) // 4
    raise ValueError(k)


@lru_cache(maxsize=None)
def ug(m, k):
    # mean with u=t-1, d=|z^2-1|^2 of u^m d^k, normalized by pi
    check(m >= 0 and k >= -2, "moment index")
    if k >= 0:
        return U * sum(
            (-1) ** (m - l) * C(m, l) * C(k, j) ** 2 * fac(2 * j + l)
            for j in range(k + 1)
            for l in range(m + 1)
        )
    r = m + 2 * k + 1
    check(r >= 0, "pole cancellation")
    if k == -2:
        return sum(
            C(r, l)
            * (-2) ** (r - l)
            * (base(l - 1) - 2 * base(l - 2) + 2 * base(l - 3))
            for l in range(r + 1)
        )
    return sum(C(r, l) * (-2) ** (r - l) * base(l - 1) for l in range(r + 1))


# Proposal stage. Index (i,j) denotes u^i d^j.
def uq(b, c):
    i, j = b
    a, l = c
    m = i + a
    k = j + l - 2

    def f(r, s, coef):
        return coef * ug(m + r, k + s) if coef else 0

    return 4 * (
        f(-2, 0, i * a)
        + f(-1, 0, i * a - i - a)
        + f(0, 0, 1 - i - a)
        + f(1, 0, 1)
        + f(1, -1, i * l + a * j - 2 * (j + l))
        + f(0, -1, 2 * (i * l + a * j))
        + f(2, -1, -j - l)
        + f(-1, 0, i * l + a * j)
        + f(0, 0, -j - l)
        + f(1, -1, 4 * j * l)
        + f(0, -1, 4 * j * l)
    )


def cross(a):
    i, j = a
    return -2 * (
        i * ug(i + 1, j - 2)
        + (i - 1 + j) * ug(i + 2, j - 2)
        - ug(i + 3, j - 2)
        + (j * (ug(i + 4, j - 3) + 2 * ug(i + 3, j - 3)) if j else 0)
    )


@lru_cache(maxsize=None)
def au(m, k):
    # Gaussian moment with the extra factor (xy)^2.
    return (
        -ug(m + 4, k)
        - 4 * ug(m + 3, k)
        - 4 * ug(m + 2, k)
        + 2 * ug(m + 2, k + 1)
        + 4 * ug(m + 1, k + 1)
        + 4 * ug(m, k + 1)
        - ug(m, k + 2)
    ) // 16


def dg(a):
    i, j = a
    return (
        ug(i + 3, j)
        + 3 * ug(i + 2, j)
        + 2 * ug(i + 1, j)
        - ug(i + 1, j + 1)
        - ug(i, j + 1)
    ) // 2 - (4 * i * au(i - 1, j) if i else 0)


def dq(a, b):
    i, j = a
    l, r = b
    m, k = i + l, j + r
    q = i * (r - 1) + l * (j - 1)
    return (
        ug(m + 1, k)
        + ug(m, k)
        + (4 * m * au(m - 1, k) if m else 0)
        + (8 * (k - 2) + 16 * (j - 1) * (r - 1)) * (au(m + 1, k - 1) + au(m, k - 1))
        + (4 * i * l * (au(m - 1, k) + au(m - 2, k)) if i * l else 0)
        + (4 * q * (au(m + 1, k - 1) + 2 * au(m, k - 1) + au(m - 1, k)) if q else 0)
    )


B = 10**82


def propose(lo, hi, gram, g):
    """Round a numerical guess on lo <= i + 2*j <= hi to units of 1/B."""
    a = [(m - 2 * j, j) for m in range(lo, hi + 1) for j in range(m // 2 + 1)]
    n = len(a)
    with localcontext() as ctx:
        ctx.prec = 124
        h = [[Dec(gram(i, j)) for j in a] + [Dec(-g(i))] for i in a]
        for k in range(n):
            pivot = h[k]
            for i in range(k + 1, n):
                row = h[i]
                r = row[k] / pivot[k]
                for j in range(k + 1, n + 1):
                    row[j] -= r * pivot[j]
        v = [Dec(0)] * n
        for i in reversed(range(n)):
            v[i] = (h[i][-1] - sum(h[i][j] * v[j] for j in range(i + 1, n))) / h[i][i]
        return {ij: int((x * B).to_integral_value()) for ij, x in zip(a, v)}


# Certificate stage. Laurent polynomials in u,d with integer coefficients.
def mul(*args):
    out = {(0, 0): 1}
    for a in args:
        if isinstance(a, int):
            out = {ij: a * c for ij, c in out.items()}
            continue
        z = {}
        for (i, j), x in out.items():
            for (l, r), y in a.items():
                k = i + l, j + r
                z[k] = z.get(k, 0) + x * y
        out = {k: v for k, v in z.items() if v}
    return out


def add(*args):
    r = {}
    for a in args:
        for k, v in a.items():
            r[k] = r.get(k, 0) + v
    return {k: v for k, v in r.items() if v}


def diff(a, s):
    return (
        {(i - 1, j): i * x for (i, j), x in a.items() if i}
        if s == 0
        else {(i, j - 1): j * x for (i, j), x in a.items() if j}
    )


one = {(0, 0): 1}
u = {(1, 0): 1}
t = add(one, u)
d = {(0, 1): 1}
di = {(0, -1): 1}
r = add(mul(t, t), mul(-1, one))
w = add(r, d)
# a16 = 16(xy)^2
a16 = add(
    mul(4, t, t),
    mul(-1, add(w, mul(-2, d), mul(2, one)), add(w, mul(-2, d), mul(2, one))),
)


def norm(p, q):
    return add(mul(4, t, p, p), mul(8, w, p, q), mul(16, t, d, q, q))


def primal(P):
    check(P[(0, 0)] == P[(1, 0)] == 2 * P[(2, 0)] == B, "primal normalization")
    check(all(i + 2 * j >= 3 or j == 0 for i, j in P), "primal jets")
    return mul(di, di, norm(add(diff(P, 0), mul(-1, P)), diff(P, 1)))


def dual(R):
    # d^2 |B J0 + perp grad(xy R/d)|^2 times 16.
    # J0 = grad(d)/(4d). (p,q) = d times the two derivatives of R/d.
    p = diff(R, 0)
    q = add(diff(R, 1), mul(-1, R, di))
    return add(
        mul(16 * B * B, t, d),
        mul(16 * B, t, add(r, mul(-1, d)), R),
        mul(-8 * B, a16, p),
        mul(16, t, R, R),
        mul(8, a16, R, add(p, mul(2, t, q))),
        mul(a16, norm(p, q)),
    )


def eval_upper(poly, scale):
    """Return a rational upper bound after collecting the full square."""
    # Each moment of negative d-degree has m <= 92 here. For k>=0
    # the moment is exact. For base(-1,-2,-3) error is <= 10/U.
    # For 0<=l<=90 base(l) error <= 16*l!/U by binomial expansion.
    # The factor 3^r from translating (v-2)^r is included explicitly.
    v = 0
    error = 0
    for (m, k), x in poly.items():
        v += x * ug(m, k)
        if k < 0:
            rr = m + 2 * k + 1
            check(0 <= rr <= 90, "translation bound")
            error += abs(x) * 100 * 3**rr * fac(rr)
    den = scale * B * B * U
    check(0 <= error * 10**12 < den and v > error, "moment accuracy")
    return (e0 + de) * Q(v + error, den)


def pair():
    check(err < Q(1, 10**155) and de < Q(1, 10**200), "Taylor bounds")
    check(U / (e0 + de) >= inv - 1 and U / e0 < inv + 1, "inverse exponential rounding")
    check(2 * (e0 + de) ** 2 < 16 and 5 * 16 < 100, "signed moment coefficient budget")
    P = propose(3, 38, uq, cross)
    P.update({(0, 0): B, (1, 0): B, (2, 0): B // 2})
    R = propose(0, 40, dq, dg)
    check(all(i >= 0 and j >= 0 and i + 2 * j <= 38 for i, j in P), "primal degree")
    check(all(i >= 0 and j >= 0 and i + 2 * j <= 40 for i, j in R), "dual degree")
    upper = eval_upper(primal(P), 1)
    lower = 4 / eval_upper(dual(R), 16)
    check(Q(33235, 100000) < lower < upper < Q(33245, 100000), "two-pole enclosure")
    check(Q(332359366, 10**9) < lower and upper < Q(332448777, 10**9), "outward bounds")
    check(3 * upper < 1, "strict comparison to 1/3")
    lo = lower * 10**9 // 1
    hi = upper * 10**9 // 1 + 1
    check((lo, hi) == (332416732, 332444512), "outward bounds at nine decimal places")
    check(hi - lo == 27780, "interval width in billionths")
    print(f"PASS  certified trial bounds   0.{lo:09d} < Gamma(pair) < 0.{hi:09d} < 1/3")


def int_shift(m, b):
    # e^b times integral from b to infinity of exp(-t) t^m.
    return sum(fac(m) // fac(i) * b**i for i in range(m + 1))


def polygons():
    check(Q(27, 10) < e0 and e0 + de < Q(11, 4), "elementary exponential bounds")
    threshold = Q(151, 100)
    check(1 / (2 * threshold) < Q(33235, 10**5), "pair separation")
    for n in range(5, 9):
        b = n - 1
        lower = (
            Q(27, 10) ** b
            * (fac(2 * n - 1) - 4 * b**n * fac(n - 1))
            / (n**3 * b ** (2 * b))
        )
        check(lower > threshold, "factorial margin")
        check(
            Q((n) ** (n + 1) * fac(n), fac(2 * n + 1))
            / Q(b**n * fac(n - 1), fac(2 * n - 1))
            == Q(n, 2 * (2 * n + 1)) * Q(n, n - 1) ** n,
            "B quotient",
        )
    check(Q(16, 11) * Q(8, 9) ** 3 > 1 and Q(11, 16) * Q(8, 7) < 1, "induction ratios")
    check(
        int_shift(7, 3) - 4 * 3**4 * int_shift(3, 3) == 74754 > threshold * 46656,
        "square",
    )
    check(int_shift(5, 2) - 4 * 8 * int_shift(2, 2) == 552, "triangle polynomial")
    # Concavity and the three chords on [2,4], followed by Jensen.
    check(max(7*x + Q(320,x) for x in (8,64)) < 472, "triangle concavity")
    for t, h in [(Q(2),15), (Q(5,2),17), (Q(3),17), (Q(4),15)]:
        check((7 - 64/(t**3+8))/t >= Q(h,10), "triangle chord endpoint")
    a = Q(61,100)
    check(a*a*e0 > 1, "exponential half step")
    lower = Q(19,10) - 2*a/5 - a*a/5 - 7*a**4/90
    check(lower > Q(157,100) and 552+64*Q(157,100)>threshold*432, "triangle remainder")
    I = int_shift(5, 3) - 36 * int_shift(3, 3) + 567 * int_shift(1, 3) - 5832 // 6
    check(I == 696, "line triple division")
    check(
        (I + Q(5832, 150) / Q(11, 4)) * (Q(1, 81) / Q(11, 4) ** 3 + Q(1, 648))
        > threshold,
        "line triple",
    )
    # Exact polynomial division and angular power series.
    for x in range(1, 10):
        check((x - 1) ** 3 == (x + 1) * (x * x - 4 * x + 7) - 8, "radial division")
        check(
            x**3 - 27 * x * x + 243 * x - 729
            == (x + 9) * (x * x - 36 * x + 567) - 5832,
            "line division",
        )
    for j in range(35):
        check((j + 1) ** 2 == C(j + 2, 2) + C(j + 1, 2), "angular series coefficient")
    # Point-energy Hessian on sample polygons. At a nontrivial nth root w,
    # 1/(1-w) = -sum(j*w**j for j in range(n))/n. Sum the difference
    # of the two powers over all roots, with zero contribution at w=1.
    for n in range(2, 19):
        for k in range(n):
            num = sum(a*b*((a+b) % n == 0) - a*b*((a+b+k+1) % n == 0)
                      for a in range(n) for b in range(n))
            check(2*num == n*(n-1-k*(n-k)), "polygon Hessian mode")
            if k:
                check((2*abs(num) == n*(n-1)) == (n == 7 and k in (3, 4)),
                      "extra polygon null modes")
    # Sum a product of geometric polynomials over nontrivial seventh roots.
    def heptagon_sum(indices):
        a = [1]
        for k in indices:
            b = [0]*(len(a)+k)
            for i, v in enumerate(a):
                for j in range(k+1):
                    b[i+j] += v
            a = b
        return 7*sum(a[::7])-sum(a)

    lists = [(3, 4, 0), (3, 3, 1), (4, 4, 6), (3, 3, 4, 4)]
    check([heptagon_sum(t) for t in lists] == [-6, -18, 0, 34], "heptagon sums")
    check(102 - Q(24**2, 4*12) - Q(36**2, 4*6) == 36, "heptagon quartic")
    print("PASS  polygon induction, sample Hessian modes, heptagon and both triple estimates")


def identities():
    # Polynomial equalities, coefficients in ascending powers.
    def power(k):
        return [(-1) ** i * C(k, i) for i in range(k + 1)]

    for p in (4, 5, 8):
        psi = power(p)
        # Laplacian in s=|x|^2 acts by 4(s phi'' + phi').
        lap = [4 * (j + 1) ** 2 * psi[j + 1] for j in range(p)]
        target = [-4 * p * i for i in power(p - 1)]
        for j, y in enumerate(power(p - 2)):
            target[j + 1] += 4 * p * (p - 1) * y
        check(lap == target, "moving bump laplacian")
    # A radially directed single atom fails (27) without centering.
    # Divide by m_c^2 and take s=|x|^2. The constant vanishes and
    # the first nonzero coefficient is negative.
    z = sp.symbols("z")
    a0 = (1 - z) ** 3
    radial = a0 + 2 * z * sp.diff(a0, z)
    deficit = sp.Poly(radial - a0**2 + z * (1 - z) ** 2, z)
    check(deficit.nth(0) == 0 and deficit.nth(1) == -2, "centering condition in (27)")

    # Homogeneous identity after clearing the denominator in (27).
    # In variables s,t,b=x.y the two sides are quadratic. Testing a
    # 3 by 3 by 3 grid verifies the identity by interpolation.
    for s in range(3):
        for v in range(3):
            for b in range(3):
                gap = s + v - 2 * b
                check(
                    2 * (s * s + v * v - b * (s + v)) == (s + v) * gap + (s - v) ** 2,
                    "pair quotient",
                )
                check(
                    (s + v + 2 * b) * gap - (s - v) ** 2 == 4 * (s * v - b * b),
                    "Gram remainder",
                )
    # Coefficients of the quadratic in the mass and signal error in (15).
    for a in range(-1, 2):
        for b in range(-1, 2):
            check(-2 * a * (a - b) + (a - b) ** 2 == -a * a + b * b, "heat completion")
    check(2 * 8 == 8**2 // 4 and 4 * 8 == 8**2 // 2, "critical energy and virial")
    check(8**2 // 2 == 4 * 8, "isotropic diagonal")
    for r in [Q(1, 7), Q(2, 5), Q(3), Q(21, 10)]:
        # Exponents: the 2D parabolic rescaling of u, grad c, c_t,
        # flux, volume and dt gives the two scale-invariant actions.
        check(
            (r**3) ** 2 / r**2 / r**2 / r**2 == 1 and (r**2) ** 2 / r**4 == 1, "scaling"
        )
        check(r**2 * (1 / r) ** 2 == 1 and r**2 * 1**2 == r**2, "tube cutoffs")
    # Independently check the gradient metric and the dual polynomial
    # expansion on an interpolation grid. Coefficients are polynomial
    # of degree <= 10 per spatial variable and <= 2 per free variable.
    for x in range(-5, 6):
        for y in range(-5, 6):
            T = x * x + y * y
            D = (T + 1) ** 2 - 4 * x * x
            A = x * y
            check(16 * A * A == 4 * T * T - (T * T + 1 - D) ** 2, "xy polynomial")
            for p in range(3):
                for q in range(3):
                    X = 2 * x * p + 4 * x * (T - 1) * q
                    Y = 2 * y * p + 4 * y * (T + 1) * q
                    n = 4 * T * p * p + 8 * (T * T - 1 + D) * p * q + 16 * T * D * q * q
                    check(X * X + Y * Y == n, "gradient norm")
                    for R in range(3):
                        value = (x * (T - 1) + x * R + A * Y) ** 2 + (
                            y * (T + 1) - y * R - A * X
                        ) ** 2
                        poly = (
                            T * D
                            + T * (T * T - 1 - D) * R
                            - 8 * A * A * p
                            + T * R * R
                            + 8 * A * A * R * (p + 2 * T * q)
                            + A * A * n
                        )
                        check(value == poly, "dual polynomial identity")
    print(
        "PASS  bump, pair symmetrization, heat completion, scaling and polynomial identities"
    )


def center_and_ring():
    threshold = Q(151, 100)
    eup = Q(272, 100)
    check(e0 + de < eup, "exponential upper")
    for m in range(3, 7):
        b = m + 1
        poly = int_shift(2 * m + 1, b) - 4 * b**m * int_shift(m + 1, b)
        improvement = 4 - Q(8 * b**m, b**m + (b + 1) ** m)
        rem = 3 * (b + 1) + (b + 2) * improvement / eup
        check(
            (Q(poly, b ** (2 * m)) + rem) * (1 / eup**b + Q(1, m**3)) > threshold,
            "center polygon degree " + str(m),
        )
    for m in range(7, 13):
        b = m + 1
        check(
            (fac(2 * m + 1) - 4 * b**m * fac(m + 1))
            * Q(27, 10) ** b
            / (m**3 * b ** (2 * m))
            > threshold,
            "center polygon induction base",
        )
    check(
        Q(26 * 27, 14**2) * Q(12, 13) ** 3 / eup > 1 and eup * Q(14**2, 26 * 27) < 1,
        "center polygon ratios",
    )
    lo, hi = Q(244948, 100000), Q(244949, 100000)
    check(lo**2 < 6 < hi**2 and 2 * hi < 5, "root enclosure")
    b = 3 + lo
    L = sum(
        C(4, j) * (2 * lo) ** (4 - j) * fac(j + 3) * (1 + 3 * b / (b + j + 4))
        for j in range(5)
    )
    # e^(-2 sqrt(6)) >= e^-5 (1 + 5 - 2 sqrt(6)).
    S = (1 / (3 + hi) ** 2 + (6 - 2 * hi) / eup**5 / (3 - lo) ** 2) / (
        8 * (2 * hi) ** 4
    )
    check(L * S > threshold, "four collinear poles")
    # Repeated entries in the noncollinear four-point calculation.
    k, A = sp.symbols("k A")
    f1 = 4/(1+(k+2)*A) - k**2/(1+k*(k+2)*A) - 1/(1-A)
    f2 = 1/(1-k*A) - 1/(1+(k+2)*A) - (1+k)/(1+k*(k+2)*A)
    q = 3*k*(k+2)*A**2 - 1
    bracket = k+1+(k-3)*(k+2)*A
    cleared = (1+(k+2)*A)*(1+k*(k+2)*A)
    check(sp.cancel(f2*cleared*(1-k*A)-(k+1)*q) == 0, "four-point constraint")
    rem = sp.rem(sp.cancel(f1*cleared*(1-A)), q, A)
    check(sp.expand(rem+(k-1)*bracket) == 0, "four-point reduction")
    check(sp.expand(3*k*(k+1)**2-(k-3)**2*(k+2)-2*(k-1)*(k+3)**2) == 0,
          "four-point elimination")
    # Collinear ODE for the monic roots of degrees 3 and 4.
    for coeff in [[0, -3, 0, 1], [3, 0, -6, 0, 1]]:
        n = len(coeff) - 1
        for j in range(n + 1):
            check(
                (j + 1) * (j + 2) * (coeff + [0, 0])[j + 2] + (n - j) * coeff[j] == 0,
                "Hermite ODE",
            )
    # Orbit currents: multiply each complex gradient by f^2.
    # Polynomials in z use an independent formal constant c = b^(m/2).
    z, c = sp.symbols("z c")
    for m in (2, 3, 4, 7, 12):
        f = z*(z**m-c)
        currents = (1/z, z**(m-1)/(z**m-c))
        moments = []
        for current in currents:
            poly = sp.Poly(sp.cancel(f**2*current),z)
            moments.append(sum(fac(i)*coef**2 for (i,), coef in poly.terms()))
        D0, D1 = fac(2*m+1), c**2*fac(m+1)
        check(moments == [D0+4*D1+c**4, D0+D1], "orbit current moments")
    # Energy defect, positive test and logarithm of the same-size ratio.
    cost, energy, G, V, U, Y = sp.symbols("cost energy G V U Y", positive=True)
    check(sp.cancel(energy-4*2*pi/cost+4*pi/cost-(energy-4*pi/cost)) == 0,
          "current defect")
    check(sp.cancel(V**2-G*(2*U*V/Y-U**2*G/Y**2)-(V-U*G/Y)**2) == 0,
          "central test square")
    x = sp.Symbol("x")
    check(sp.series((2/x-3)*sp.log(1+x)-1, x, 0, 2).removeO() == 1-4*x,
          "rate ratio correction")
    # Finite budget examples. No topological conclusion is inferred by sampling.
    for m in range(2, 32):
        sigma = Q(1, 2 * (m + 1))
        check(m * (1 + sigma) < m + 1 < (m + 1) * (1 + sigma) < m + 2, "strict budgets")
        feasible = {
            (center, orbits)
            for center in range(m + 2)
            for orbits in range(3)
            if 0 < center + m * orbits <= m + 1 and center % m in (0, 1)
        }
        check(
            feasible == {(1, 0), (0, 1), (m, 0), (1, 1), (m + 1, 0)}, "atomic patterns"
        )
        for x in [Q(j, 16) for j in range(17)]:
            site = (1 + sigma) * min(1, 2 - 2 * x)
            vertex = (1 + sigma) * min(1, 2 * x)
            check(max(site, vertex) == 1 + sigma and site < m, "short-time edge")
    print("PASS  center and ring, four-point comparisons and elimination, sample orbit budgets")


def outer_radius():
    # (41) with 1/3 <= r <= 3/5, k=2n-1. Bound the exponential
    # by (9/10)^k and bound the two ratios at their largest n=100.
    check(Q(11, 4) ** 2 < Q(3, 2) ** 5, "exp(2/5)")
    check(
        Q(11, 4) * Q(3, 2) * (1 + Q(3, 5)) / (1 - Q(3, 5)) ** 3 < 104, "radius factor"
    )
    check(104 * 100 * 199 * Q(9, 10) ** 199 < Q(1, 100), "outer radius at n=100")
    check(Q(101, 100) * Q(201, 199) * Q(9, 10) ** 2 < 1, "outer radius induction")
    # Partial fractions at 0, +/-sqrt(3). Odd Laurent indices.
    # 1/f^2 = z^-6 sum_{j>=0} (j+1)*3^j z^(-2j).
    for l in range(1, 42, 2):
        a = Q(1, 9) if l == 1 else 0
        a += Q(2, 36) * (l - 3) * 3 ** ((l - 1) // 2)
        j = (l - 5) // 2
        check(a == (0 if j < 0 else (j + 1) * 3**j), "Laurent test on the line triple")
    print("PASS  radius test, induction and sample Laurent coefficients")


def action_checks():
    # Test the reciprocal-density identity for k=1/tau. Work in one
    # coordinate with A=(log u)_x, B=c_x; the reaction is separate.
    k, A, Bx, Ax, Bxx = sp.symbols("k A B Ax Bxx")
    density = -k*(Ax + A**2 - Bxx - A*Bx) - k*Bxx
    transport = -k*(Ax + A*(-k*A-Bx)) - k*(1+k)*A**2
    check(sp.expand(density-transport) == 0, "reciprocal density cancellation")
    check([Q(1,2)+1/p-1/q for p,q in [(Q(1),Q(12,7)),(Q(3,2),Q(3))]]
          == [Q(11,12),Q(5,6)] and Q(1,2)+Q(1,3)==Q(5,6), "heat exponents")
    # Log-energy comparison, transfer scale, and the annular estimates.
    # If F'= -D and -F <= C(1+log(1+D)), then the exponential
    # integrating factor uses the derivative of A+t, where A'=D.
    for i in range(1, 11):
        d = Q(1, 2**i)
        for D in [0, 1, 2, 10**4, 10**16]:
            h = d * d / (1 + d * d * D)
            check(0 < h <= d * d and h * D < 1, "zoom for (16)")
        check(Q(1, 4**i) / Q(1, 2**i) == d, "weighted tail in (19)")
    # The linear penalty cancels in the centered second difference.
    # The existence of the maximum follows analytically from o(i).
    i, delta, left, center, right = sp.symbols("i delta left center right")
    penalized = (
        left - delta * (i - 1) - 2 * (center - delta * i) + right - delta * (i + 1)
    )
    check(sp.expand(penalized) == left - 2 * center + right, "penalty in (17)")
    # Triangular tent identity on log annuli for an arbitrary signed mass offset.
    for N in range(2, 27):
        q = [Q((j + 3) ** 2, N**3) for j in range(N + 1)]
        W = [min(j, N - j) for j in range(N + 1)]
        F = [sum(q[: j + 1]) - Q(1, 5) for j in range(N)]
        check(
            sum(W[j] * q[j] for j in range(N + 1))
            == sum((W[j] - W[j + 1]) * F[j] for j in range(N)),
            "summation by parts",
        )
    # Radial jump and log-energy units; all masses here are multiples of pi.
    check(-2 * 8 * 4 // 2 == -32, "two cross terms in the obstruction")
    # The base-2 sequence r=2^-k satisfies L >= r^-4/4 for k>=2
    # since log(8/r)=(k+3)log 2 and log 2 < 1.
    for k in range(2, 21):
        r = Q(1, 2**k)
        check(r ** (-4) / 2 - (k + 3) > r ** (-4) / 4, "affine correction annulus")
        check(1 / (r * r * (r ** (-4) / 4)) == 4 * r * r, "Hessian cost")
    print("PASS  scale normalization, discrete annuli and obstruction factors")


def main():
    symmetrization()
    transported_bump()
    tail()
    energy()
    stationary()
    two_scales()
    cutoff_and_peak()
    geometry()
    barriers()
    moving_moments()
    flux_and_rate()
    terminal_trace()
    pair_flux()
    pair_energy()
    if len(totals) != 14 or sum(totals) != 182:
        raise ArithmeticError("Incomplete Newtonian checks")
    print(f"Newtonian identities: {sum(totals)} checks in {len(totals)} groups passed.")

    identities()
    polygons()
    center_and_ring()
    outer_radius()
    action_checks()
    pair()

    print("All 20 groups passed. Only finite calculations are checked.")


if __name__ == "__main__":
    main()
