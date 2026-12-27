# On the First Kac–Weisfeiler Conjecture

**Zeyu Hao and Liangyun Chen** · Preprint

[Read the paper (PDF)](KW1_Rechecked.pdf) · [LaTeX source](KW1_Rechecked.tex) · [Verification scripts](tests/) · [Expected output](results/)

The paper proposes a proof of the first Kac–Weisfeiler conjecture. Let $L$ be a finite-dimensional restricted Lie algebra over an algebraically closed field of characteristic $p>0$. The conjecture asserts that

$$
M(L)=p^{(\dim L-\operatorname{ind} L)/2},
$$

where $M(L)$ is the largest dimension of a simple module for the ordinary universal enveloping algebra $U(L)$, with the $p$-character allowed to vary. The index is the minimum dimension of a stabilizer for the coadjoint action.

## Reproduce the computations

The 11 scripts test selected identities and boundary cases over finite fields. The arguments in the paper are independent of these computations.

The archived results were obtained with 64-bit Python 3.12.16 and NumPy 2.3.5. In a fresh Python 3.12 environment, run the following commands from the repository root.

```sh
python -m pip install "numpy==2.3.5"
python run_checks.py
```

The [runner](run_checks.py) executes each script in a separate process and compares its standard output with the corresponding text file in [results](results/). A successful run prints 11 lines beginning with `Passed`. The runner stops at the first failure and leaves the expected outputs unchanged.

For example, [balanced_pbw.py](tests/balanced_pbw.py) checks symmetric products and commutators in characteristics 5 and 7. At the boundary of the strict inequalities, the script requires specific nonzero errors. These are the expected failures of stronger identities, as recorded in [balanced_pbw.txt](results/balanced_pbw.txt).

## Build the paper

The bibliography is included in the source. To rebuild the PDF with [Tectonic](https://tectonic-typesetting.github.io/), run

```sh
tectonic KW1_Rechecked.tex
```

The manuscript includes a declaration of generative AI use immediately before the references.
