# Strong resolution, collision scales and multiplicities at the first singular time of planar Keller–Segel flow

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
December 26, 2026 · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Finite calculations](verify.py) · [Citation](CITATION.cff) · [Zenodo collection](https://doi.org/10.5281/zenodo.25651505)

## What does a terminal atom tell us?

The answer depends on how the signal evolves. In the plane with a diffusing signal and any $\tau>0$, suppose that the first singular time $T$ is finite. If $M<16\pi$, there is exactly one concentrating peak. No symmetry is required. Its width and displacement from the singular point are both $o(\sqrt{T-t})$. Subtracting its $8\pi$ profile leaves a fixed remainder in strong $L^1$. Under cyclic symmetry of order $k$ the same conclusion holds for $M<8\pi k$ and the maximum lies at the rotation center.

With a Newtonian field, several peaks can arrive at one point. For example, at a two-peak collision the maxima approach $a\pm2\sqrt{T-t}\,e+o(\sqrt{T-t})$ for a fixed direction $e$. Their heights become asymptotically equal. For each cluster the limiting configuration determines the relative squared widths and the logarithmic rate. The density of the terminal remainder determines each width to relative error $o(1)$.

## Reading guide

| Question | Result and proof |
| --- | --- |
| Which local bound yields strong resolution for the parabolic–parabolic system? | Theorem A, (2)–(3), Sections 17–21. A uniform gap below $16\pi$ on balls of radius $\kappa\sqrt{T-t}$ suffices. |
| What survives under the weaker cumulative action bound? | Theorem B, (4) and (19)–(23). The trace is quantized and the parabolic limits are stationary along common selected scales. Section 22 shows why the unrestricted instantaneous energy estimate fails. |
| How does symmetry enter? | Theorem E, Section 29. Cyclic symmetry gives the plane result above. Radial symmetry removes the total mass restriction on the plane and on the Neumann disk. |
| How do Newtonian peaks form and separate? | Theorems 1–3, Sections 2–14. Theorem 2 gives rigidity for critical ancient and nonzero bounded-mass entire solutions. Section 16 gives the terminal equivalent (N.67). |
| Which initial measures and continuations are possible? | Theorem C, Sections 23–25. The strict atom gap gives regularizing mild data. The full diagonal condition (25) also permits pure finite sums of $8\pi$ atoms until collision. It excludes every first singular trace of the regular flow. |
| What sets the rate? | Theorem D, Sections 26–28 and 30.1–30.3. Formula (33) is a variational principle. Appendix A compares the pair normalization with the two-pole literature. |
| Which configurations can be realized? | Theorems 4 and F, Sections 15 and 30. Smooth compactly supported data give regular polygons and a center with a regular orbit at every strictly admissible mass. Both three-point shapes occur. |

For the normalized radial disk in [AIM Problem 373](https://github.com/MColbrook/AIM/blob/main/problems/373-keller-segel-collapse-quantization.md), **[Hongyun Peng and Lingda Xu](https://doi.org/10.13140/RG.2.2.13817.51046) already proved the mass equality $m=8\pi$, full-time strong $L^1$ resolution and subparabolic width** on December 7, 2026. See their Theorem 1.1 and Propositions 3.1 and 3.3. Section 29.2 gives an independent alternative proof of the equality by transport on selected scales, using the same two radial estimates of [Mao, Liu and Li](https://arxiv.org/abs/2611.37285). Section 29.3 localizes the energy argument for arbitrary relaxation time.

The mild theory under a strict atom gap is due to [Bedrossian and Masmoudi](https://doi.org/10.1007/s00205-014-0796-z). The new endpoint classification depends on the full diagonal trace in (25). It does not apply to continuations allowing a smaller trace. The unrestricted fully parabolic multiple-cluster problem remains open here.

## Certified trial bounds

Write $\lambda_j^2=8/u(\xi_j,t)$ at each selected Newtonian maximum. If $-\ell(P)$ is the dominant flux eigenvalue, the squared slope of $\log(\sqrt{T-t}/\lambda_j)$ against $\sqrt{-\log(T-t)}$ is $\Gamma(P)=\ell(P)/(4\pi)$. For one peak $\Gamma=1/2$. For two peaks the energy calculation gives

$$
 0.332359366 < \Gamma_{\rm pair} < 0.332448777 < 1/3 .
$$

The endpoints bound the result using explicit rational trials of weighted degrees at most 22 and 24. The interval has width $0.000089411$. Optimality at these degrees is unproved. Every three- and four-point equilibrium, every regular polygon with at least three vertices and every regular polygon with an additional center has $\Gamma<50/151$. The comparison for general asymmetric equilibria with five or more points remains open.

## Reproducing the checks

Use Python 3.8 or newer with SymPy installed in the interpreter environment. Isolated mode ignores user-site packages. Run these commands in the directory containing the paper.

~~~sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
~~~

The single script reads no input files. Its first 14 groups perform 182 symbolic and finite checks of the Newtonian calculations. Six further groups check polynomial identities, polygon and triple inequalities, the central orbit and collinear four-point estimates, the radius test, discrete scale examples and the two-pole trials. Decimal arithmetic proposes coefficients. Integer and rational arithmetic bound the energies of the chosen trials after collecting both squared expressions.

The script checks finite calculations. Analytic arguments establish the energy estimates, compactness, quantization, variational convergence, continuation criterion and winding argument. The finite orbit examples do not simulate the flow.

To rebuild the paper in a separate directory, run

~~~sh
mkdir -p build
tectonic --outdir build main.tex
~~~

The bibliography is included in the source. The files are distributed under the [MIT License](LICENSE).
