"""Exact finite examples of the partition functional and the PBW intersection.

Run with Python 3.9 or later, using only the standard library. The enveloping
algebras here are ordinary enveloping algebras, with no restricted relations.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations_with_replacement, product
from math import comb


def accumulate(target, key, value, p):
    value = (target.get(key, 0) + value) % p
    if value:
        target[key] = value
    else:
        target.pop(key, None)


def heisenberg(p):
    """Use x < s < z and [x,s] = z. Polynomial tuples have low degrees first."""
    @lru_cache(None)
    def ell(word):
        terms = {(0, 0, 0): 1}
        for letter in word:
            updated = {}
            for (i, j, k), c in terms.items():
                if letter == 'x':
                    # s^j x = x s^j - j s^(j-1) z.
                    accumulate(updated, (i+1, j, k), c, p)
                    if j:
                        accumulate(updated, (i, j-1, k+1), -j*c, p)
                elif letter == 's':
                    accumulate(updated, (i, j+1, k), c, p)
                else:
                    accumulate(updated, (i, j, k+1), c, p)
            terms = updated
        return sum(c for (i, j, k), c in terms.items()
                   if k == 0 or (j+1) % p == 0) % p

    @lru_cache(None)
    def lift(word):
        if not word:
            return (1,)
        # A subset of the remaining positions completes the first block.
        n = len(word)
        out = [0]*n
        for mask in range(1 << (n-1)):
            block, rest = [word[0]], []
            for i, v in enumerate(word[1:]):
                (block if mask & (1 << i) else rest).append(v)
            scalar = ell(''.join(block))
            if scalar:
                for j, c in enumerate(lift(''.join(rest)), len(block)-1):
                    out[j] = (out[j] + scalar*c) % p
        return tuple(out)

    def difference(left, right):
        return tuple((a-b) % p for a, b in zip(lift(left), lift(right)))

    def ad_x(word):
        for i, letter in enumerate(word):
            if letter == 's':
                yield word[:i] + 'z' + word[i+1:]

    words = relations = 0
    for n in range(6):
        for letters in product('xsz', repeat=n):
            word = ''.join(letters)
            words += 1
            assert lift(word)[0] == int('z' not in word)
            assert sum(map(ell, ad_x(word))) % p == 0
            assert all(sum(column) % p == 0
                       for column in zip(*(lift(w) for w in ad_x(word))))
            for i in range(n-1):
                if word[i:i+2] == 'xs':
                    a, b = word[:i], word[i+2:]
                    assert difference(word, a+'sx'+b) == (0,) + lift(a+'z'+b)
                    relations += 1
    assert lift('z'+'s'*(p-1)) == (0,)*(p-1) + (1,)
    assert difference('x'+'s'*p, 'sx'+'s'*(p-1)) == (0,)*p + (1,)
    print(f"p={p}  words={words}  adjacent xs tests={relations}  "
          f"Lambda(z s^{p-1})=t^{p-1}  "
          f"Lambda(x s^{p})-Lambda(s x s^{p-1})=t^{p}  PASS")


def rank(columns, p, min_degree=0):
    """Gaussian elimination on sparse columns with normalized leading pivots."""
    pivots = {}
    for original in columns:
        col = {w: c for w, c in original.items() if len(w) >= min_degree}
        while col:
            lead = max(col, key=lambda w: (len(w), w))
            coeff = col[lead]
            if lead not in pivots:
                scalar = pow(coeff, -1, p)
                pivots[lead] = {w: (scalar*c) % p for w, c in col.items()}
                break
            for w, c in pivots[lead].items():
                accumulate(col, w, -coeff*c, p)
    return len(pivots)


def triangular(p, n, d):
    """Compute the actual ad(x) matrix by the product rule and PBW reduction."""
    # Order by height, then by starting row. Height changes introduce
    # actual noncommuting inversions and hence nonzero lower PBW terms.
    roots = [(i, i+h) for h in range(1, n) for i in range(1, n-h+1)]
    idx = {r: i for i, r in enumerate(roots)}
    weights = [j-i for i, j in roots]

    def bracket(a, b):
        i, j = roots[a]
        k, l = roots[b]
        if j == k:
            yield idx[i, l], 1
        if i == l:
            yield idx[k, j], -1

    simple = [idx[i, i+1] for i in range(1, n)]
    action = [[term for x in simple for term in bracket(x, a)]
              for a in range(len(roots))]

    @lru_cache(None)
    def normal(word):
        for pos in range(len(word)-1):
            a, b = word[pos:pos+2]
            if a > b:
                before, after = word[:pos], word[pos+2:]
                out = dict(normal(before + (b, a) + after))
                for root, sign in bracket(a, b):
                    for w, c in normal(before + (root,) + after):
                        accumulate(out, w, sign*c, p)
                return tuple(out.items())
        return ((word, 1),)

    def column(word):
        result = {}
        for i, a in enumerate(word):
            for root, sign in action[a]:
                for w, c in normal(word[:i]+(root,)+word[i+1:]):
                    accumulate(result, w, sign*c, p)
        return result

    v = {(idx[1, 2],): 1}
    for _ in range(p):
        nxt = {}
        for w, c in v.items():
            for z, b in column(w).items():
                accumulate(nxt, z, c*b, p)
        v = nxt
    assert v == {(idx[1, p+2],): (-1) % p}
    lie_rank = rank([column((a,)) for a in range(len(roots))], p)
    assert lie_rank == n*(n-1)//2 - (n-1)

    groups = defaultdict(list)
    lower = 0
    for degree in range(d+1):
        for word in combinations_with_replacement(range(len(roots)), degree):
            weight = sum(weights[i] for i in word)
            col = column(word)
            assert all(sum(weights[i] for i in w) == weight+1 for w in col)
            lower += any(len(w) < degree for w in col)
            groups[weight].append(col)
    dim = sum(map(len, groups.values()))
    assert dim == comb(len(roots)+d, d)
    # Columns of different input weights have disjoint row supports.
    full = sum(rank(cols, p) for cols in groups.values())
    projected = sum(rank(cols, p, 2) for cols in groups.values())
    assert full - projected == lie_rank
    assert lower > 0
    print(f"p={p}  n={n}  d={d}  (ad x)^{p}(E_12)=-E_1{p+2}  "
          f"PBW dimension={dim}  columns with lower terms={lower}")
    print(f"  rank={full}  rank after deleting degrees 0 and 1={projected}  "
          f"difference={full-projected}  rank on L={lie_rank}  PASS")
    normal.cache_clear()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")
    print("Heisenberg partition functional over F_p[t], all words of length 0 to 5")
    print("Tests cover reduction modulo t, ell and Lambda on ad x, and adjacent commutators.")
    for prime in (2, 3, 5, 7):
        heisenberg(prime)
    print()
    print("Strictly upper triangular matrices over F_p, x=sum E_(i,i+1)")
    for params in ((2, 4, 9), (3, 5, 6), (5, 7, 4)):
        triangular(*params)
