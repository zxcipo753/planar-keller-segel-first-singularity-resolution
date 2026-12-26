#!/usr/bin/env python3
"""Exact calculations for the accompanying Keller–Segel article. Requires SymPy.

These checks cover the displayed algebra, normalizations, a synthetic pair of
profiles and the two-pole energy bounds. The compactness, uniform estimates
and limiting arguments for the PDE require analytic proofs.
"""

import sympy as S

pi = S.pi
rat = S.Rational
mc = 8 * pi
checks = []
totals = []


def equal(name, expression, expected=0):
    difference = S.simplify(expression - expected)
    if difference != 0:
        raise ArithmeticError(f"{name} failed, difference {difference}")
    checks.append(name)


def positive(name, expression):
    if S.factor(expression).is_positive is not True:
        raise ArithmeticError(f"{name} failed for {expression}")
    checks.append(name)


def section(name):
    print(f"PASS  {name}  ({len(checks)} checks)")
    totals.append(len(checks))
    checks.clear()


def laplacian_radial(f, r):
    return S.diff(f, r, 2) + S.diff(f, r) / r


def virial(m):
    return 4 * m - m**2 / (2 * pi)


def symmetrization():
    x, y, X, Y, p, q, P, Q = S.symbols("x y X Y p q P Q", real=True)
    dx, dy = x - X, y - Y
    sq = dx**2 + dy**2
    unsym = -(dx * p + dy * q) / (2 * pi * sq)
    swap = (dx * P + dy * Q) / (2 * pi * sq)
    theta = (dx * (p - P) + dy * (q - Q)) / sq
    equal("pair interchange", (unsym + swap) / 2, -theta / (4 * pi))
    theta_quad = theta.subs({p: 2 * x, P: 2 * X, q: 2 * y, Q: 2 * Y})
    equal("quadratic pair kernel", theta_quad, 2)
    m, delta = S.symbols("m delta", positive=True)
    equal("virial", 4 * m - theta_quad * m**2 / (4 * pi), virial(m))
    equal("virial roots", virial(m), m * (mc - m) / (2 * pi))
    positive("finite horizon sign", -virial(mc + delta))
    r = S.symbols("r", positive=True)
    equal("degree of K", r * (-r * dx) / (2 * pi * r**2 * sq), -dx / (2 * pi * sq))
    equal("critical mass", virial(mc))
    section("field, pair counting and critical virial")


def transported_bump():
    g, r, R, w = S.symbols("g r R w", positive=True)
    psi = S.exp(-1 / g)
    equal("composition gradient", S.diff(psi, g) / psi, 1 / g**2)
    equal("composition Hessian", S.diff(psi, g, 2) / psi, 1 / g**4 - 2 / g**3)
    a, b = R, R + w
    disk = a * a - r * r
    ann = (r * r - a * a) * (b * b - r * r)
    for label, f, edge in (("disk", disk, a), ("inner", ann, a), ("outer", ann, b)):
        equal(label + " zero", f.subs(r, edge))
        # After multiplication by g^4 the drift and lower order terms vanish
        # at the edge. The remaining coefficient is the squared derivative.
        coefficient = (1 - 2 * f) * S.diff(f, r) ** 2 + f**2 * laplacian_radial(f, r)
        positive(label + " leading term", coefficient.subs(r, edge))
    section("disk and annulus tests")


def tail():
    m, a, h, d, C = S.symbols("m a h d C", positive=True)
    x, y, z = S.symbols("x y z", real=True)
    # The inner and outer radii in (13) are 1/4 and 2.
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
    # With positive slack L in (15), R^2 H = C I - L and G = I + R^2 H.
    I, L = S.symbols("I L", positive=True)
    RH = C * I - L
    G = I + RH
    beta = 2 / (1 + C)
    equal("differential estimate slack", (2 - beta) * G - 2 * RH, 2 * L / (1 + C))
    positive("power tail exponent", beta)
    positive("moment growth exponent", 2 - beta)
    r = S.symbols("r", positive=True)
    equal(
        "logarithmic weight primitive",
        S.diff(-(r ** (-beta)) / beta, r),
        r ** (-beta - 1),
    )
    section("critical exterior gain and power tail")


def energy():
    u, e, m, r = S.symbols("u e m r", positive=True)
    P = (u + e) * S.log(u + e) - e * S.log(e)
    G = u - e * S.log(1 + u / e)
    equal("regularized entropy", S.diff(P, u, 2), 1 / (u + e))
    equal("drift primitive", S.diff(G, u), u * S.diff(P, u, 2))
    equal("entropy endpoint", S.limit(P, e, 0, dir="+"), u * S.log(u))
    ell = S.log(r**2 + e**2) / 2
    lap = laplacian_radial(ell, r)
    equal("regularized Laplacian", lap, 2 * e**2 / (r**2 + e**2) ** 2)
    enclosed = 2 * pi * r**2 / (r**2 + e**2)
    equal("kernel radial integral", S.diff(enclosed, r), 2 * pi * r * lap)
    equal("kernel primitive at zero", enclosed.subs(r, 0))
    equal("kernel total mass", S.limit(enclosed, r, S.oo), 2 * pi)
    equal(
        "entropy and interaction homogeneity", 2 * m - m * m / (4 * pi), virial(m) / 2
    )
    equal("energy at critical scaling", 2 * mc - mc**2 / (4 * pi))
    v, b = S.symbols("v b", real=True)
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
    z, r, lam = S.symbols("z r lam", positive=True)
    v = S.Function("v")(z)
    # Formal z-derivatives, with v_zbar = -exp(v)/4.
    mixed = -S.exp(v) / 4
    equal("holomorphic stress", S.diff(mixed, z) - S.diff(v, z) * mixed)
    q = S.exp(-v / 2)
    equal(
        "linearized stress equation",
        S.diff(q, z, 2) / q,
        -(S.diff(v, z, 2) - S.diff(v, z) ** 2 / 2) / 2,
    )
    U = 8 * lam**2 / (lam**2 + r**2) ** 2
    V = -2 * S.log(lam**2 + r**2)
    equal("elliptic profile", -laplacian_radial(V, r), U)
    equal("zero flux", S.diff(U, r), U * S.diff(V, r))
    mass = mc * r**2 / (lam**2 + r**2)
    equal("radial field", S.diff(V, r), -mass / (2 * pi * r))
    equal("mass primitive", S.diff(mass, r), 2 * pi * r * U)
    equal("origin mass", mass.subs(r, 0))
    equal("total mass", S.limit(mass, r, S.oo), mc)
    equal("capture fraction", mass.subs(r, z * lam) / mc, z**2 / (1 + z**2))
    moment = mc * lam**2 * (S.log(1 + r**2 / lam**2) + lam**2 / (lam**2 + r**2) - 1)
    equal("second moment primitive", S.diff(moment, r), 2 * pi * r**3 * U)
    equal("origin moment", moment.subs(r, 0))
    equal(
        "logarithmic divergence", S.limit(moment / S.log(r), r, S.oo), 2 * mc * lam**2
    )
    equal("peak normalization", U.subs({r: 0, lam: S.sqrt(8)}), 1)
    h = S.symbols("h", positive=True)
    equal(
        "normalized bubble back in physical units",
        U.subs({r: r / h, lam: S.sqrt(8)}) / h**2,
        U.subs(lam, S.sqrt(8) * h),
    )
    section("Liouville identity, profile, capture and divergent moment")


def two_scales():
    # Only synthetic profiles at one slice. These are not proposed solutions.
    n, R = S.symbols("n R", positive=True)
    d = 1 / n
    sep = 4 * d  # Parabolic positions -2 and +2. A slice example only.
    l1, l2 = d**2, d**4
    equal("larger scale vs distance", S.limit(l1 / sep, n, S.oo))
    equal("unequal scales", S.limit(l2 / l1, n, S.oo))
    for i, (own, other) in enumerate(((l1, l2), (l2, l1)), start=1):
        equal(f"rescaled parabolic radius {i}", S.limit(own / d, n, S.oo))
        equal(
            f"core {i} reciprocal future length",
            S.limit((own / S.sqrt(8)) ** 2 / d**2, n, S.oo),
        )
        # On the R*own disk, the other center is >= sep-R*own away for n large.
        leak = (
            pi * (R * own) ** 2 * 8 * other**2 / (other**2 + (sep - R * own) ** 2) ** 2
        )
        equal(f"other profile on disk {i}", S.limit(leak, n, S.oo))
    equal("uncovered mass for the pair", S.limit(2 * mc / (1 + R**2), R, S.oo))
    section("two model profiles with coalescing centers and unequal scales")


def cutoff_and_peak():
    R, gamma, tail, time, H = S.symbols("R gamma tail time H", positive=True)
    x, y = S.symbols("x y", real=True)
    equal("superscaled localized moment", S.limit((x * x + y * y) / R**2, R, S.oo))
    equal("two tail errors with quarter budgets", -gamma + 2 * gamma / 4, -gamma / 2)
    equal("cutoff time error at diffusive time", (time * R**2) / R**2, time)
    positive("strict contradiction margin at half budget", gamma * time / 2)
    positive("initial atom forward obstruction", -virial(mc + tail))
    equal("critical persistence virial", virial(mc))
    Q = 8 * H**2 / (H**2 + x**2 + y**2) ** 2
    equal("peak height and width", Q.subs({x: 0, y: 0}) * H**2, 8)
    Hess = S.hessian(Q, (x, y)).subs({x: 0, y: 0})
    for i in range(2):
        for j in range(2):
            equal(f"peak Hessian {i}{j}", Hess[i, j], -32 / H**4 if i == j else 0)
    # Dilation term in (26) in divergence form.
    W = S.Function("W")(x, y)
    equal(
        "dilation divergence",
        -(S.diff(x * W, x) + S.diff(y * W, y)) / 2,
        -W - (x * S.diff(W, x) + y * S.diff(W, y)) / 2,
    )
    section("cutoff budgets, initial sign, peak Hessian and similarity drift")


def geometry():
    x, y, a, b = S.symbols("x y a b", real=True)
    D = (x - a) ** 2 + (y - b) ** 2
    G = (x * x + y * y + a * a + b * b) / 4 - 2 * S.log(D)
    equal("point gradient x", S.diff(G, x), x / 2 - 4 * (x - a) / D)
    equal("point gradient y", S.diff(G, y), y / 2 - 4 * (y - b) / D)
    equal("translation cancellation", S.diff(G, x) + S.diff(G, a), (x + a) / 2)
    equal(
        "one unordered pair in the inertia",
        sum(d * S.diff(G, d) for d in (x, y, a, b)),
        (x * x + y * y + a * a + b * b) / 2 - 4,
    )
    n, r = S.symbols("n r", positive=True)
    equal("configuration inertia by dilation", -virial(mc * n) / mc, 4 * n * (n - 1))
    c = S.symbols("cosine", real=True)
    radial = (r - r * c) / (2 * r * r * (1 - c))
    equal("polygon radial contribution", radial, 1 / (2 * r))
    equal(
        "equilibrium radius equation",
        2 * r * (r / 2 - 4 * (n - 1) * radial),
        r * r - 4 * (n - 1),
    )
    equal("pair radius", 4 * (2 - 1), 2**2)
    equal("pair balance", S.diff(G, x).subs({x: 2, a: -2, y: 0, b: 0}))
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
    return S.diff(f, r, 2) + 5 * S.diff(f, r) / r


def barriers():
    r, t, b, H = S.symbols("r t b H", positive=True)
    p = S.symbols("p", positive=True)
    equal(
        "singular radial drift",
        laplacian_radial(r ** (-p), r) + 4 * S.diff(r ** (-p), r) / r,
        lap6(r ** (-p), r),
    )
    equal("six-dimensional power", -lap6(r ** (-p), r), p * (4 - p) * r ** (-p - 2))
    equal(
        "preliminary margin", -lap6(r ** (-rat(7, 2)), r) * r ** rat(11, 2), rat(7, 4)
    )
    equal("boundary balance", b ** rat(3, 4) * S.sqrt(b) ** (-rat(7, 2)), 1 / b)
    equal(
        "improved comparison",
        -lap6(b * r ** (-4) * (1 + H * r - H * S.sqrt(b) / r), r) * r**6 / b,
        3 * H * r + 5 * H * S.sqrt(b) / r,
    )
    equal("sharp boundary balance", b * S.sqrt(b) ** (-4), 1 / b)
    transient = (r * r + t) ** (-rat(3, 2))
    equal(
        "removability margin",
        (S.diff(transient, t) - lap6(transient, r)) * (r * r + t) ** rat(7, 2),
        rat(3, 2) * r * r + rat(33, 2) * t,
    )
    positive("strict decay on annulus", 1 - rat(1, 4))
    positive("first-pass decay on annulus", 1 - rat(3, 4) * rat(1, 4))
    # Exact radial heat evolution of r^{-4} at positive time.
    T = r ** (-4) * (1 - (1 + r * r / (4 * t)) * S.exp(-r * r / (4 * t)))
    equal("explicit transient", S.diff(T, t), lap6(T, r))
    equal("transient initial trace", S.limit(T, t, 0, dir="+"), r ** (-4))
    equal("transient at zero", S.limit(T, r, 0, dir="+"), 1 / (32 * t * t))
    section("critical annular barriers and transients")


def moving_moments():
    x, y, a, h = S.symbols("x y a h", real=True)
    r2 = x * x + y * y
    Q = a * (x * x - y * y) + 2 * h * x * y
    f = r2 * Q

    def lap(g):
        return S.diff(g, x, 2) + S.diff(g, y, 2)

    equal("harmonic quadratic", lap(Q))
    equal("trace-free correction", lap(f), 12 * Q)
    equal("quartic pair at zero", (x * S.diff(f, x) + y * S.diff(f, y)) / r2, 4 * Q)
    equal("critical angular coefficient", 12 - 2 * mc / pi, -4)
    equal("radial fourth moment", lap(r2**2), 16 * r2)
    equal("critical quartic cancellation", 16 - 2 * mc / pi)
    e, A, I = S.symbols("e A I", real=True)
    equal("virial derivative", virial(mc + e), -4 * e - e**2 / (2 * pi))
    equal("angular elimination", I - 4 * e + 2 * A + (-4 * A) / 2, I - 4 * e)
    equal("forbidden extended variance", 4 * e - 4 * e * 2, -4 * e)
    r, r0, R, b, q = S.symbols("r r0 R b q", positive=True)
    M = S.Function("M")(r)
    Ur = 2 * r * (mc - M)
    equal(
        "moving primitive operator",
        virial(M) - 2 * r * S.diff(M, r) - S.diff(Ur, r) - Ur / r,
        -((mc - M) ** 2) / (2 * pi),
    )
    U = mc * b * q * S.log(1 + r**2 / (b * q))
    equal("bubble primitive", S.diff(U, r), 2 * r * (mc - mc * r * r / (b * q + r * r)))
    equal(
        "primitive in inner units",
        U.subs(r, R * S.sqrt(b)) / b,
        mc * q * S.log(1 + R * R / q),
    )
    equal("zero-amplitude limit", S.limit(U, q, 0, dir="+"))
    equal("matching coefficient", S.limit(U / (2 * b * S.log(r)), r, S.oo), mc * q)
    harmonic = S.log(r / r0) / S.log(R / r0)
    torsion = (r0 * r0 - r * r + (R * R - r0 * r0) * harmonic) / 4
    equal("annulus harmonic function", laplacian_radial(harmonic, r))
    equal("Poisson barrier", laplacian_radial(torsion, r), -1)
    equal("inner trace", torsion.subs(r, r0))
    equal("outer trace", torsion.subs(r, R))
    equal("first singular forcing", -laplacian_radial(R - r, r), 1 / r)
    equal("second singular forcing", -laplacian_radial(1 / r0 - 1 / r, r), 1 / r**3)
    section("moving moments, angular cancellation, matching and continuation")


def flux_and_rate():
    r, n, t = S.symbols("r n t", positive=True)

    def model(g, m):  # Exact for one center. Leading radial far field otherwise.
        return laplacian_radial(g, r) - (r / 2 - 4 * m / r) * S.diff(g, r) - g

    equal("far field r^-2", model(r ** (-2), n), (4 - 8 * n) / r**4)
    equal("far field r^-4", model(r ** (-4), n), 1 / r**4 + (16 - 16 * n) / r**6)
    W = 8 / r**4 + 2 / r**2
    equal("scalar exterior solution", model(W, 1))
    equal(
        "scalar conserved flux",
        2 * pi * r * (S.diff(W, r) - (r / 2 - 4 / r) * W),
        -2 * pi,
    )
    chi = S.Function("chi")(r)
    equal(
        "inner flux primitive",
        S.diff(r * S.diff(chi, r) - 4 * chi, r),
        r * S.diff(chi, r, 2) - 3 * S.diff(chi, r),
    )
    equal("inner flux coefficient", 2 * pi * 4, mc)
    equal("one-core squared log constant", 2 * (2 * pi) / mc, rat(1, 2))
    ell, L, E, Z = S.symbols("ell L E Z", positive=True)
    equal(
        "log derivative",
        2 * Z * (-(-4 * ell * E / (mc * L)) / E),
        8 * ell * Z / (mc * L),
    )
    equal("scale vs squared scale", 8 * ell / mc / 4, 2 * ell / mc)
    off, loss = S.symbols("off loss", positive=True)
    F = S.Matrix([[-loss - off, off], [off, -loss - off]])
    v = S.Matrix([rat(1, 2), rat(1, 2)])
    equal("reflected positive eigenvector", (F * v + loss * v).norm() ** 2)
    equal("pair eigenvalue gap", F.trace() + 2 * loss, -2 * off)
    z = S.symbols("z", positive=True)
    a, h = S.symbols("a h", positive=True)
    equal("gradient-length slack", a * a / (a + h) - (a - h), h * h / (a + h))
    # Both cones of the asymmetric envelope at an earlier contact.
    dt = S.symbols("dt", nonnegative=True)
    excess = S.exp(2 * z) * S.exp(-2 * (z + dt))
    equal("earlier contact to later tail", excess, S.exp(-2 * dt))
    positive("strict Harnack tail budget", 2 - rat(1, 4))
    scale_gamma = S.sqrt(2 * ell / mc)
    equal("mass clock coefficient", 4 * ell / (2 * mc * scale_gamma), scale_gamma)
    equal(
        "slow squared width change",
        S.limit(S.sqrt(t + h * S.sqrt(t)) - S.sqrt(t), t, S.oo),
        h / 2,
    )
    section("exterior flux, signs and rate factors")


def terminal_trace():
    r, n, eps = S.symbols("r n eps", positive=True)
    N = n + 1
    exterior = -laplacian_radial(r ** (-3), r) - 4 * N * S.diff(r ** (-3), r) / r
    equal("outer terminal singular barrier", exterior, 3 * (4 * N - 3) / r**5)
    positive("all multiplicities terminal margin", 3 * (4 * N - 3))
    equal("simple terminal margin", exterior.subs(n, 0) * r**5, 3)
    positive("terminal time-exponent slack", rat(3, 2) - (1 + rat(1, 4)))
    equal(
        "scalar terminal density",
        S.limit(r**2 * (8 * r ** (-4) + 2 * r ** (-2)), r, S.oo),
        2,
    )
    a, v, d = S.symbols("A v d", positive=True)
    ell = 2 * pi
    angular = 2 * pi * 2 * a / (d * d)
    equal("scalar trace angular coefficient", d * d * angular / a, 2 * ell)
    equal("width from the trace", d**4 * angular / (2 * ell), d**2 * a)
    k = S.symbols("k", integer=True, positive=True)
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
    r, ell = S.symbols("r ell", positive=True)
    c = S.symbols("c", real=True)  # cosine of the polar angle about P_+
    gamma = ell / (4 * pi)
    out = -ell / 8
    equal("flux in the mean equation", out / (2 * pi), -gamma / 4)
    equal("energy from the two holes", -2 * out, pi * gamma)
    equal("relative error at an inner circle", r**3 * r ** (-4) * r**2 * r, r**2)
    equal(
        "power barrier at a pole",
        laplacian_radial(r**3, r) - 4 * S.diff(r**3, r) / r,
        -3 * r,
    )

    # The other pole is at distance four from the origin of this chart.
    other_sq = 16 + 8 * c * r + r * r
    weight = 256 * S.exp(r * c + r * r / 4) / (r**4 * other_sq**2)
    b = c + r / 2 - 4 * (4 * c + r) / other_sq
    equal("normalization of the weight", S.limit(r**4 * weight, r, 0), 1)
    equal("regular radial drift", S.diff(weight, r) / weight + 4 / r, b)
    C2, C3, C4 = (S.chebyshevt(k, c) for k in (2, 3, 4))
    a = (2 + C2) / 8
    expansion = 2 * a * r - C3 * r**2 / 16 + C4 * r**3 / 64
    equal(
        "drift expansion through the cubic", S.series(b, r, 0, 4).removeO(), expansion
    )
    equal(
        "weight through the quadratic",
        S.series(r**4 * weight, r, 0, 3).removeO(),
        1 + a * r * r,
    )

    # Average monomials in cos(theta) by the constant Fourier coefficient.
    def mean(poly):
        return sum(
            coef * S.binomial(k, k // 2) / 2**k
            for (k,), coef in S.Poly(poly, c).terms()
            if k % 2 == 0
        )

    equal("second-order angular mean", mean(a), rat(1, 4))
    equal("cubic harmonic mean", mean(C3))
    equal("quartic harmonic mean", mean(C4))
    equal("mixed angular term", mean(2 * a**2), rat(9, 64))
    equal("printed angular polynomial", mean((3 + 4 * C2 + C4) / 128), rat(3, 128))
    mean_rhs = -gamma * r**3 / 4 + mean(expansion * (1 + a * r * r))
    primitive = 1 + S.integrate(S.series(mean_rhs, r, 0, 4).removeO(), (r, 0, r))
    finite_part = S.expand(primitive).coeff(r, 4)
    equal("coefficient at order two", S.expand(primitive).coeff(r, 2), rat(1, 4))
    equal("finite part of the angular mean", finite_part, rat(9, 256) - gamma / 16)
    A = finite_part - rat(3, 128)
    equal("regular part and squared log constant", rat(3, 16) - 16 * A, gamma)
    equal("lower endpoint for the regular part", A.subs(ell, 2 * pi), -rat(5, 256))
    equal("zero regular part", A.subs(ell, 3 * pi / 4))
    section("two-pole flux, angular expansion and regular part")


def pair_energy():
    """Circle and ray integrals used in the two bounds for Gamma."""
    z, t, r, c = S.symbols("z t r c", positive=True)

    # Apply (1+z*d/dz) twice to the geometric series.
    def count(f):
        return S.factor(f + z * S.diff(f, z))

    coeffs = count(count(1 / (1 - z)))
    equal("squared Fourier coefficients", coeffs, (1 + z) / (1 - z) ** 3)
    avg = t ** (-4) * coeffs.subs(z, 1 / t**2)
    equal("mean of the algebraic weight", avg, (t**2 + 1) / (t**2 - 1) ** 3)
    remainder = (7 * t**2 - 1) / (t * (t**2 + 1))
    equal("reciprocal weight division", 1 / (t * avg), t**3 - 4 * t + remainder)
    positive("strict excess in the circle bound", remainder.subs(t, 1 + z))
    equal(
        "polynomial integral",
        S.integrate(S.exp(1 - t) * (t**3 - 4 * t) / 2, (t, 1, S.oo)),
        4,
    )
    equal("circle threshold", S.Integer(2) / 4, rat(1, 2))

    f = 1 + c * r / 2 + r**2 / 16
    J_integrand = r**3 * S.exp(-r * r / 4 - c * r) * f**2
    rho = 256 * S.exp(r * c + r**2 / 4) / (r**4 * (16 + 8 * c * r + r * r) ** 2)
    equal("ray reciprocal", J_integrand * r * rho, 1)
    equal(
        "decrease of the ray integrand",
        -S.diff(J_integrand, c),
        r**4 * S.exp(-r * r / 4 - c * r) * f * (f - 1),
    )
    k = S.symbols("k", integer=True, positive=True)
    w = S.exp(-r * r / 4 - c * r)
    equal(
        "primitive for Gaussian recurrence",
        2 * S.diff(r ** (k - 1) * w, r) / w,
        2 * (k - 1) * r ** (k - 2) - r**k - 2 * c * r ** (k - 1),
    )
    m = S.symbols("M0", positive=True)
    M = [m, 2 - 2 * c * m]
    for j in range(2, 8):
        M.append(S.expand(2 * (j - 1) * M[j - 2] - 2 * c * M[j - 1]))
    J = sum(coef * M[j] for (j,), coef in S.Poly(r**3 * f**2, r).terms())
    equal("ray at pi/2", J.subs(c, 0), 19)
    middle = J.subs(c, rat(1, 2))
    equal("ray at pi/3", middle, rat(1805, 128) - rat(1135, 256) * m)
    positive("middle sector slack for M0 > 3/4", 11 - middle.subs(m, rat(3, 4) + z))
    inner = J.subs(c, S.sqrt(3) / 2)
    equal("ray at pi/6", inner, rat(815, 128) - 177 * S.sqrt(3) * m / 256)
    positive("inner sector slack", rat(13, 2) - inner)
    bound = 4 * rat(1, 6) * (rat(2, 13) + rat(1, 11) + rat(1, 19))
    equal("reflected sectors", bound, rat(1616, 8151))
    positive("strict lower comparison", bound - rat(3, 16))
    positive("nonempty interval", rat(1, 2) - bound)
    section("two-pole energy, Fourier sum, Gaussian recurrence and sector bounds")


if __name__ == "__main__":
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
    print(
        f"All {sum(totals)} checks in {len(totals)} groups passed. Analytic PDE arguments require separate review."
    )
