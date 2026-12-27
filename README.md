# On the First Kac–Weisfeiler Conjecture

**Zeyu Hao and Liangyun Chen** · Preprint

[Paper (PDF)](KW1_Rechecked.pdf) · [LaTeX source](KW1_Rechecked.tex) · [Python scripts](tests/)

Let $L$ be a finite-dimensional restricted Lie algebra over an algebraically closed field of characteristic $p>0$. This paper proposes a proof of the first Kac–Weisfeiler conjecture,

$$
M(L)=p^{(\dim L-\mathrm{ind}(L))/2},
$$

where $M(L)$ is the maximum dimension of a simple module for the ordinary universal enveloping algebra $U(L)$ as the $p$-character varies. The index of $L$ is the minimum dimension of a stabilizer for the coadjoint action.

## Computations

With Python 3.12, run all 11 scripts from the repository root.

```sh
python -m pip install "numpy==2.3.5"
python run_checks.py
```

The [runner](run_checks.py) prints the output of each script and stops if a computation fails. The proofs in the paper are independent of these examples.
