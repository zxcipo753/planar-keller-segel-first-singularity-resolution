# Strong resolution, collision scales and multiplicities at the first singular time of planar Keller–Segel flow

[Peiwei Wu](https://orcid.org/0009-0008-3096-1669) and [Qian Peng](https://orcid.org/0009-0009-2486-2485)  
December 26, 2026 · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Exact calculations](verify.py) · [Citation](CITATION.cff)

## What happens at a collision?

For the planar parabolic–elliptic Keller–Segel equation with Newtonian field, a terminal atom of mass $16\pi$ can form from two peaks. At distance scale $d=\sqrt{T-t}$ from the collision point $a$, their locations are $a\pm 2d e+o(d)$ for a fixed unit vector $e$. Their heights become asymptotically equal even without a symmetry assumption on the data.

For a cluster of $n$ peaks let $\lambda_j^2=8/u(\xi_j,t)$, where $\xi_j$ is the corresponding local maximum. In fixed coordinates the tuple of rescaled maxima approaches a configuration $P$. An elliptic problem on the plane punctured at $P$ gives a flux matrix $F(P)$. If $-\ell$ is its dominant eigenvalue and $v$ its positive right eigenvector of sum one, then within that cluster

$$
\frac{\lambda_j^2}{\sum_{k=1}^n\lambda_k^2}\longrightarrow v_j,
\qquad
\frac{\log(d/\lambda_j)}{\sqrt{-\log(T-t)}}\longrightarrow
\sqrt{\frac{\ell}{4\pi}}.
$$

For one peak $\ell/(4\pi)=1/2$. For a pair, the weighted energy calculation in Appendix A gives $3/16<1616/8151<\ell/(4\pi)<1/2$. The distinction between the two rates follows from the elliptic problem alone.

## Results in the paper

| Result | Location |
| --- | --- |
| Strong $L^1$ resolution into a fixed remainder and profiles centered at continuously differentiable peaks | Theorem 1, Sections 6–7 |
| Rigidity of critical ancient solutions and nonzero entire solutions of uniformly bounded mass | Theorem 2, Sections 2–6 |
| Convergence of labeled maxima, finite length of the auxiliary barycenters, and selection of relative widths | Theorem 3, Sections 8–14 |
| Continuity of the first singular time and weak continuity of the terminal measure. A single point of multiplicity $n$ is realizable exactly when $M>8\pi n$ | Theorem 4, Section 15 |
| Uniform angular limit of the terminal density and a multiplicative equivalent for each width | Section 16, equation (67) |

The classical initial data are smooth, bounded, nonnegative and integrable. There is no moment or entropy hypothesis. Section 15.3 states the separate consequence for nonnegative $L^1$ mild data. The existence proof gives smooth compactly supported examples with regular polygon configurations for all admissible $n\ge2$.

The exterior operator and its two-pole analysis appear in [Seki, Sugiyama and Velázquez](https://doi.org/10.1088/0951-7715/26/2/319). The paper derives the exterior limit for general solutions, uses the fluxes to select the widths and passes uniformly to the terminal trace.

## Reproducing the calculations

Use Python 3 with SymPy installed in the active interpreter environment. Isolated mode ignores user-site packages. From the directory containing the manuscript, run

```sh
python3 -I -B -W error verify.py
```

The 182 checks in 14 groups cover identities, signs, limits, sample orbit counts and the rational estimates in Appendix A. The unequal-width profiles describe individual test slices. The symmetric test matrix has prescribed transfer and loss. The script neither integrates the evolution nor computes the two-pole solution. The proofs of compactness, comparison, convergence and realization are analytic.

To check file integrity, run the following command before rebuilding.

```sh
shasum -a 256 -c SHA256SUMS.txt
```

The LaTeX source includes its bibliography. To build a separate copy with Tectonic, run

```sh
mkdir -p build
tectonic --outdir build main.tex
```

The release is distributed under the [MIT License](LICENSE).
