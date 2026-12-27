"""Finite-field tests of some intermediate identities. Python 3.8+, stdlib.

These checks concern specific matrices, not all Lie algebras or the generic
point. No calculation of a generic rank in the text depends on randomness.
Run without -O, which would switch off assertions.
"""
from itertools import combinations, combinations_with_replacement, product
from math import comb, prod
from random import Random


def dependencies(vectors, p):
    """Basis of the space of relations, as a list of coefficient tuples.

    Each coordinate uses one base-256 digit. All operations on a packed
    vector are coordinatewise, since (p-1)**2+(p-1) < 256. A translation
    table then reduces each digit modulo p. The last block carries the
    column operations on an identity matrix.
    """
    assert 1 < p <= 13
    vectors = list(vectors)
    if not vectors:
        return []
    m, n = len(vectors[0]), len(vectors)
    reduce_digits = bytes(i % p for i in range(256))

    def reduce_int(v):
        data = v.to_bytes(m + n, 'little').translate(reduce_digits)
        return int.from_bytes(data, 'little')

    pivots = {}
    null = []
    mask = (1 << (8 * m)) - 1
    for j, col in enumerate(vectors):
        assert len(col) == m
        v = int.from_bytes(bytes(a % p for a in col), 'little')
        v += 1 << (8 * (m + j))
        while v & mask:
            lowbit = v & -v
            shift = 8 * ((lowbit.bit_length() - 1) // 8)
            c = (v >> shift) & 255
            if shift not in pivots:
                pivots[shift] = reduce_int(pow(c, -1, p) * v)
                break
            v = reduce_int(v + (p - c) * pivots[shift])
        else:
            sol = tuple((v >> (8 * m)).to_bytes(n, 'little'))
            assert any(sol)
            assert all(sum(sol[j] * vectors[j][i] for j in range(n)) % p == 0
                       for i in range(m))
            null.append(sol)
    assert len(null) + len(pivots) == n
    return null


def span_rank(columns, p):
    return len(columns) - len(dependencies(columns, p))


def test_koszul():
    """Check freedom of the monomials with leading exponent below p."""
    count = 0
    for p in (2, 3, 5, 7):
        for n in range(1, p + 1):
            for d in range(p, (p + 2 if p == 7 else 2*p + 2)):
                # Partition by the exact weight to keep the matrices small.
                by_weight = {}
                for t in combinations_with_replacement(range(n), d):
                    if t.count(0) < p:
                        by_weight.setdefault(sum(t), []).append(t)
                dim, rank = sum(map(len, by_weight.values())), 0
                for a, src in by_weight.items():
                    dst = by_weight.get(a + 1, [])
                    idx = {t: j for j, t in enumerate(dst)}
                    cols = []
                    for t in src:
                        col = [0] * len(dst)
                        for j, c in enumerate(t):
                            if c + 1 == n:
                                continue
                            u = tuple(sorted(t[:j] + (c + 1,) + t[j+1:]))
                            col[idx[u]] += 1
                        cols.append(col)
                    rank += span_rank(cols, p)
                # D^p=0. The following equality means all blocks have length p.
                assert p * rank == (p-1) * dim, (p, n, d, dim, rank)
                count += 1
    print("Jordan blocks: free summands checked in", count, "cases")


def matmul(A, B, p):
    """Dense square matrices with sparse shortcuts, ordinary row convention."""
    n = len(A)
    answer = []
    for row in A:
        z = [0] * n
        for j, a in enumerate(row):
            if a:
                for k, b in enumerate(B[j]):
                    z[k] += a * b
        answer.append([v % p for v in z])
    return answer


def power(A, p):
    C = A
    for _ in range(p - 1):
        C = matmul(C, A, p)
    return C


def flatten(A):
    return tuple(v for row in A for v in row)


def powers_check(mats, p, expected):
    """Verify pairwise commutation, closure and two consecutive power ranks."""
    for j, A in enumerate(mats):
        for B in mats[:j]:
            assert matmul(A, B, p) == matmul(B, A, p)
    r = len(mats)
    first = [power(A, p) for A in mats]
    second = [power(A, p) for A in first]
    f = list(map(flatten, first))
    g = list(map(flatten, second))
    originals = list(map(flatten, mats))
    assert span_rank(originals, p) == r
    assert span_rank(originals + f, p) == r
    assert span_rank(f, p) == span_rank(g, p) == span_rank(f + g, p) == expected


class DividedPowers:
    def __init__(self, p, heights):
        self.p = p
        self.heights = heights
        self.n = len(heights)
        self.q = tuple(p**r for r in heights)
        self.terms = list(product(*(range(q) for q in self.q)))
        self.dim = len(self.terms)
        self.index = {a: i for i, a in enumerate(self.terms)}
        self.mul = {}
        for i, a in enumerate(self.terms):
            for j, b in enumerate(self.terms):
                c = tuple(x + y for x, y in zip(a, b))
                if c in self.index:
                    coef = prod(comb(u, v) for u, v in zip(c, a)) % p
                    if coef:
                        self.mul[i, j] = (self.index[c], coef)

    def diff(self, i, direction, step=1):
        a = list(self.terms[i])
        a[direction] -= step
        return self.index.get(tuple(a))

    def wd(self, i, j, direction):
        """Divided monomial i times partial_direction of monomial j."""
        return self.mul.get((i, self.diff(j, direction)))

    def derivations(self):
        """Basis of W together with the higher powers of its translations."""
        return ([(i, a, 1) for i in range(self.n) for a in range(self.dim)] +
                [(i, 0, self.p**j) for i, r in enumerate(self.heights)
                 for j in range(1, r)])

    def matrix(self, vector):
        ans = [[0] * self.dim for _ in range(self.dim)]
        for v, (i, a, s) in zip(vector, self.derivations()):
            if not v:
                continue
            for b in range(self.dim):
                z = self.mul.get((a, self.diff(b, i, s)))
                if z:
                    c, t = z
                    ans[c][b] += v * t
        return [[u % self.p for u in row] for row in ans]


def check_witt(heights, seed):
    p = 5
    A = DividedPowers(p, heights)
    n, N = A.n, sum(heights)
    W = A.derivations()
    size = n * A.dim
    m = n // 2
    index = p**m if n % 2 else 2 * p**(m-1)
    expected = N - m if n % 2 else N - m + 1
    rng = Random(seed)
    for attempt in range(1, 61):
        xi = [[rng.randrange(p) for _ in range(A.dim)] for _ in range(n)]
        cols = []
        for i, a, s in W:
            col = []
            for j, b, _ in W[:size]:
                value = 0
                z = A.mul.get((a, A.diff(b, i, s)))
                if z:
                    c, t = z
                    value += t * xi[j][c]
                if s == 1:
                    z = A.wd(b, a, j)
                    if z:
                        c, t = z
                        value -= t * xi[i][c]
                col.append(value % p)
            cols.append(col)
        h = dependencies(cols[:size], p)
        H = dependencies(cols, p)
        assert len(h) >= index
        if len(h) != index or len(H) != index + N - n:
            continue
        mats = list(map(A.matrix, H))
        if span_rank([flatten(power(a, p)) for a in mats], p) != expected:
            continue
        powers_check(mats, p, expected)
        print("W", heights, "sample", attempt, "(dim h, dim H, power ranks) =",
              (len(h), len(H), expected, expected))
        return
    raise AssertionError(("W: no suitable sample", heights))


def check_current(p):
    """One-variable central extension of sl2 tensor O, acted on by W(1).
    Compute the reduced relations with both PBW and Poisson brackets,
    independently, for one nonzero character on the upper modes.
    """
    from functools import lru_cache
    a = (p - 1)//2
    inv2 = pow(2, -1, p)
    # W_i=q^i d/dq, then U_i in sl2 basis e,h,f in increasing mode order.
    # The central generator is already specialized at 1.
    E = list(range(p+3))

    def U(i, j):
        return p + 3*i + j

    P = list(range(U(1, 0), U(a+1, 0)))
    N = list(range(U(a+1, 0), U(p, 0)))
    rng = Random(3900 + p)
    eta = {i: rng.randrange(1, p) for i in N}
    # Metric tr(xy) and brackets on e,h,f, in this order.
    brackets = {(0,1):(0,-2), (0,2):(1,1), (1,2):(2,-2)}

    def add(u, c, v):
        for term, x in v.items():
            new = (u.get(term, 0) + c*x) % p
            if new:
                u[term] = new
            else:
                u.pop(term, None)

    @lru_cache(None)
    def lie(x, y):
        if x == y:
            return {}
        if x > y:
            return {k: -c % p for k, c in lie(y, x).items()}
        z = {}
        if y < p:
            if x + y <= p:
                z[(x + y - 1,)] = (y - x) % p
        elif x < p:
            i, j = divmod(y-p, 3)
            if i and i+x <= p:
                z[(U(i+x-1,j),)] = i
        else:
            i, j = divmod(x-p, 3)
            k, l = divmod(y-p, 3)
            if i+k < p and j != l:
                h, c = brackets[min(j,l), max(j,l)]
                z[(U(i+k,h),)] = (c if j < l else -c) % p
            if i+k == p and j+l == 2:
                z[()] = i*(2 if j == 1 else 1) % p
        return z

    # Jacobi for the specialized relations, including the scalar term.
    for x, y, z in combinations(E + P + N, 3):
        res = {}
        for i, j, k in ((x,y,z), (y,z,x), (z,x,y)):
            for t, c in lie(i, j).items():
                if t:
                    add(res, c, lie(t[0], k))
        assert not res

    @lru_cache(None)
    def pbw(t):
        for i in range(len(t)-1):
            if t[i] > t[i+1]:
                x,y = t[i:i+2]
                z = dict(pbw(t[:i]+(y,x)+t[i+2:]))
                for term, coef in lie(x,y).items():
                    add(z, coef, pbw(t[:i]+term+t[i+2:]))
                return z
        return {t: 1}

    def standard(f, quantum):
        z = {}
        for t, b in f.items():
            add(z, b, pbw(t) if quantum else {tuple(sorted(t)): 1})
        return z

    def restrict(f):
        result = {}
        for t, c in f.items():
            s = tuple(i for i in t if i not in eta)
            add(result, c*prod(eta[i] for i in t if i in eta), {s: 1})
        return result

    def commute(f,g,quantum):
        z = {}
        for u,b in f.items():
            for v,c in g.items():
                if quantum:
                    add(z, b*c, pbw(u+v))
                    add(z, -b*c, pbw(v+u))
                else:
                    for i,x in enumerate(u):
                        for j,y in enumerate(v):
                            rest = u[:i]+u[i+1:]+v[:j]+v[j+1:]
                            for word, val in lie(x,y).items():
                                add(z,b*c*val,{tuple(sorted(rest+word)): 1})
        return restrict(z)

    def linear(i):
        return {(i,): 1}

    def casimir(i):
        e,h,f = [U(i,j) for j in range(3)]
        return {(e,f):inv2,(f,e):inv2,(h,h):inv2**2 % p}

    # Rows are indexed by N. Solve for l_x.
    def scalars(f):
        vals = []
        for z in N:
            res = commute(f, linear(z), False)
            assert set(res).issubset({()})
            vals.append(res.get((),0))
        return vals

    cols = [scalars(linear(i)) for i in P]
    assert span_rank(cols,p) == len(P)
    X = {}
    for x in E:
        F = linear(x)
        if x == 0:
            add(F, 1, casimir(a))
        (r,) = dependencies(cols + [scalars(F)], p)
        for i,c in zip(P,r):
            add(F, c*pow(r[-1],-1,p), linear(i))
        X[x] = F
        for z in N:
            assert not commute(F, linear(z), False)
            assert not commute(F, linear(z), True)

    # In B_x=x+l_x, the P terms strictly raise the N-index or land
    # in the center. Compute each trace with the actual Lie bracket.
    rho = {}
    for i in E:
        B_i = {w:c for w,c in X[i].items() if len(w)==1}
        rho[i] = inv2*sum(c*lie(w[0],n).get((n,),0)
                           for w,c in B_i.items() for n in N) % p
    # Subtract projected X_f and compare the residual constants.
    count = 0
    for x, y in combinations(E,2):
        cl = commute(X[x], X[y], False)
        qu = commute(X[x], X[y], True)
        trace_prediction = sum(cl.get((i,),0)*rho[i] for i in E) % p
        slope = cl.get((1,), 0)  # coefficient of W_1 in f
        for i in E:
            coef = cl.get((i,),0)
            add(cl, -coef, restrict(standard(X[i], False)))
            add(qu, -coef, restrict(standard(X[i], True)))
        assert set(cl).issubset({()}) and set(qu).issubset({()})
        correction = (qu.get((),0) - cl.get((),0)) % p
        predicted = -(a+1) * 3 * a * inv2**2 * slope % p
        assert correction == predicted == trace_prediction
        count += int(correction != 0)
    assert count > 0
    print("Central current sl2, p =", p, "PBW vs Poisson pairs", comb(len(E),2),
          "nonzero scalar corrections", count)


def check_melikian(seed):
    """M(1,1) built directly from its defining brackets over F_5."""
    p = 5
    A = DividedPowers(p, (1, 1))
    d = A.dim
    # The five blocks are W_1, W_2, functions, tilde W_1, tilde W_2.
    basis = list(product(range(5), range(d)))
    n = len(basis)

    def bracket(i, j):
        u, a = basis[i]
        v, b = basis[j]
        if u > v:
            return {l: (-c) % p for l, c in bracket(j, i).items()}
        z = {}

        def add(t, mult, pair):
            if pair is not None:
                w, c = pair
                idx = t*d + w
                z[idx] = (z.get(idx, 0) + mult*c) % p
        if u < 2:
            add(v, 1, A.wd(a, b, u))
            if v < 2:
                add(u, -1, A.wd(b, a, v))
            elif v == 2:
                add(2, -2, A.wd(b, a, u))
            else:
                add(u+3, -1, A.wd(b, a, v-3))
                add(v, 2, A.wd(b, a, u))
        elif u == 2 and v == 2:
            add(3, 2, A.wd(b, a, 1))
            add(3, -2, A.wd(a, b, 1))
            add(4, 2, A.wd(a, b, 0))
            add(4, -2, A.wd(b, a, 0))
        elif u == 2:
            add(v-3, 1, A.mul.get((a, b)))
        elif u != v:
            add(2, 1, A.mul.get((a, b)))
        return {l: c for l, c in z.items() if c}

    brackets = [[bracket(i, j) for j in range(n)] for i in range(n)]
    # Jacobi for every triple of distinct basis elements.
    for i, j, k in combinations(range(n), 3):
        res = {}
        for u, v, w in ((i,j,k), (j,k,i), (k,i,j)):
            for l, a in brackets[u][v].items():
                for h, b in brackets[l][w].items():
                    res[h] = res.get(h, 0) + a*b
        assert not any(x % p for x in res.values())

    def adjoint(x):
        M = [[0] * n for _ in range(n)]
        for i, c in enumerate(x):
            for j, bracket_ij in enumerate(brackets[i]):
                for k, a in bracket_ij.items():
                    M[k][j] += c*a
        return [[v % p for v in row] for row in M]

    rng = Random(seed)
    for attempt in range(1, 61):
        xi = [rng.randrange(p) for _ in range(n)]
        cols = [[sum(xi[h] * c for h, c in z.items()) % p for z in row]
                for row in brackets]
        h = dependencies(cols, p)
        assert len(h) >= 3
        if len(h) != 3:
            continue
        mats = list(map(adjoint, h))
        if span_rank([flatten(power(a, p)) for a in mats], p) != 2:
            continue
        powers_check(mats, p, 2)
        print("M(1,1) sample", attempt, "(dimension, dim h, power ranks) =",
              (n, len(h), 2, 2))
        return
    raise AssertionError("Melikian: no suitable sample")


def check_second_kind(p, heights):
    """Compute the ranks of the two Chevalley-Eilenberg boundary maps
    for the second-kind H on two variables with theta=x^(q-1) dx.
    Overall bracket sign is immaterial. Also test Jacobi on the same triples.
    """
    A = DividedPowers(p, heights)
    n = A.dim
    pairs = list(combinations(range(n), 2))
    col = {pair: i for i, pair in enumerate(pairs)}

    def add_to(u, coef, v):
        for i, x in v.items():
            a = (u.get(i, 0) + coef*x) % p
            if a:
                u[i] = a
            else:
                u.pop(i, None)

    def insert(basis, vec):
        while vec:
            j = min(vec)
            if j not in basis:
                inv = pow(vec[j], -1, p)
                basis[j] = {i: inv*v % p for i, v in vec.items()}
                return
            add_to(vec, -vec[j], basis[j])

    def twisted_x(i):
        x, y = A.terms[i]
        if x:
            return A.index[x - 1, y], 1
        return A.index[A.q[0] - 1, y], -1

    def bracket(i, j):
        res = {}
        for u, v, sign in ((i, j, 1), (j, i, -1)):
            a, c = twisted_x(u)
            z = A.mul.get((a, A.diff(v, 1)))
            if z:
                l, b = z
                add_to(res, c*sign, {l: b})
        return res

    table = {pair: bracket(*pair) for pair in pairs}
    b2, b3 = {}, {}
    for row in table.values():
        insert(b2, row.copy())
    for i, j, k in combinations(range(n), 3):
        row = {}
        for a, b, c, s in ((i,j,k,1), (j,k,i,1), (i,k,j,-1)):
            for l, v in table[a,b].items():
                if l != c:
                    pos = col[min(l, c), max(l, c)]
                    add_to(row, v * (s if l < c else -s), {pos: 1})
        if row:
            jacobi = {}
            for pos, x in row.items():
                add_to(jacobi, x, table[pairs[pos]])
            assert not jacobi
            insert(b3, row)
    h2 = len(pairs) - len(b3) - len(b2)
    print("H second kind p =", p, "heights", heights,
          "(dim, rank d2, rank d3, dim H^2) =", (n, len(b2), len(b3), h2))
    assert len(b2) == n and h2 == 0



def check_obstruction():
    """The exact rank calculation in the auxiliary counterexample of the audit."""
    P = 5
    B = {i: [] for i in range(71)}
    for term in combinations_with_replacement(range(15), P):
        B[sum(term)].append(term)


    def derivative(column):
        result = {}
        for term, value in column.items():
            for i, j in enumerate(term):
                if j == 14:
                    continue
                row = tuple(sorted(term[:i] + (j + 1,) + term[i + 1:]))
                result[row] = (result.get(row, 0) + value) % P
        return {row: a for row, a in result.items() if a}


    def rank(start, power):
        pivots = {}
        for term in B[start]:
            col = {term: 1}
            for _ in range(power):
                col = derivative(col)
            while col:
                row = min(col)
                a = col[row]
                if row not in pivots:
                    inv = pow(a, -1, P)
                    pivots[row] = {r: v * inv % P for r, v in col.items()}
                    break
                for r, v in pivots[row].items():
                    w = (col.get(r, 0) - a * v) % P
                    if w:
                        col[r] = w
                    else:
                        col.pop(r, None)
        return len(pivots)


    n, a, b, c = len(B[34]), rank(34, 1), rank(30, 4), rank(30, 5)
    print("dimension, rank D, rank D^4, rank D^5:", n, a, b, c)
    print("dimension of kernel modulo intersection:", n - a - b + c)
    assert (n, a, b, c) == (414, 407, 362, 356)
    assert n - a - b + c == 1



"""Additional tests for the revision. All arithmetic is exact."""


def check_perturbation(p, e):
    """Test (R+sX_{g0 f})^q=R^q+s X_f on weight spaces.

    B=Fp[x_0,...,x_{e-1},w]/(x_i^p,w^p). D is the sum of
    (x_0...x_{i-1})^(p-1) d/dx_i. The closed frame has dual basis
    D,D^p,...,D^(p^(e-1)),d/dw. On a weight mu, X_g acts by
    multiplication by sum_i mu_i Delta_i(g).
    Sparse operators are represented by their columns.
    """
    q = p**e
    dim = p*q
    rng = Random(13987+p+e)

    def apply(mat, v):
        out = {}
        for i, u in v.items():
            for j, b in mat[i].items():
                out[j] = (out.get(j, 0) + b*u) % p
        return {i: u for i, u in out.items() if u}

    def power_op(mat, n):
        res = [{i: 1} for i in range(dim)]
        while n:
            if n & 1:
                res = [apply(mat, v) for v in res]
            n >>= 1
            if n:
                mat = [apply(mat, v) for v in mat]
        return res

    D = []
    for i in range(dim):
        col = {}
        for j in range(e):
            coeff = (i // p**j) % p
            if coeff and i % (p**j) == 0:
                col[i-1] = coeff
        D.append(col)
    dw = [{i-q: i//q} if i >= q else {} for i in range(dim)]
    delta = [power_op(D, p**j) for j in range(e)] + [dw]
    assert not any(power_op(D, q))
    assert apply(power_op(D, q-1), {q-1: (-1)**e}) == {0: 1}

    def scaled_sum(vecs, coeffs):
        out = {}
        for v, c in zip(vecs, coeffs):
            for i, u in v.items():
                out[i] = (out.get(i, 0) + u*c) % p
        return {i: u for i, u in out.items() if u}

    def times(v, i):
        return {j+i: b for j, b in v.items()
                if all((j // p**r) % p + (i // p**r) % p < p for r in range(e+1))}

    weights = list(product(range(p), repeat=e+1))
    if len(weights) > 64:
        weights = rng.sample(weights, 64)
    for index, mu in enumerate(weights):
        s = 1 + index % (p-1)
        f = {2*q: 1, 3*q: index % p}
        g = {i+q-1: (-1)**e * u % p for i,u in f.items()}
        mult = scaled_sum([apply(op,g) for op in delta], mu)
        term = scaled_sum([apply(op,f) for op in delta], mu)
        pert = [scaled_sum([v, times(mult,i)], [1,s]) for i,v in enumerate(D)]
        target = [scaled_sum([times(term,i)], [s]) for i in range(dim)]
        assert power_op(pert,q) == target, (p,e,index)
    print('Perturbation (p, e, q, dim B, weights) =', (p, e, q, dim, len(weights)))

def check_lift():
    """Directly power the lifted operator on nine unit variables in char 5.

    Height one, n=8, m=4. Work over F_5[t]/(t^5-t-1).
    y=(w0,w1,z1,v1,z2,v2,z3,v3,v) with y_i^5=1.
    theta=c dlog(w0)+dlog(w1), h=sum b_i(z_i v_i-1)+e(1-z1).
    R=v(V+(lam-h)D), D=Delta_1-c^(-1)Delta_0.  The tested
    contractions are da+lam*theta, including a non-exact one.
    """
    from functools import lru_cache
    p = 5
    one, zero = (1,0,0,0,0), (0,)*5
    def num(a):
        return (a%5,0,0,0,0)
    @lru_cache(None)
    def add(a,b):
        return tuple((x+y)%5 for x,y in zip(a,b))
    def neg(a):
        return tuple((-x)%5 for x in a)
    @lru_cache(None)
    def mul(a,b):
        f = [0]*9
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                f[i+j] += x*y
        for i in range(8,4,-1):
            f[i-5] += f[i]
            f[i-4] += f[i]
        return tuple(x%5 for x in f[:5])
    def fpow(a,n):
        b = one
        while n:
            if n & 1:
                b = mul(b,a)
            a = mul(a,a)
            n >>= 1
        return b
    def inv(a):
        assert a != zero
        b = fpow(a, 5**5-2)
        assert mul(a,b) == one
        return b
    def total(v):
        a = zero
        for x in v:
            a = add(a,x)
        return a
    def rank(rows):
        pivots = {}
        for row in rows:
            for i,x in enumerate(row):
                x = row[i]
                if x == zero:
                    continue
                if i not in pivots:
                    pivots[i] = [mul(v,inv(x)) for v in row]
                    break
                row = [add(a,neg(mul(x,b))) for a,b in zip(row,pivots[i])]
        return len(pivots)

    t = (0,1,0,0,0)
    assert fpow(t,5) == add(t,one)
    c = t
    b = (one,fpow(t,2),fpow(t,3))
    D = [neg(inv(c)),one] + [zero]*7
    V = [zero,zero,b[0],neg(b[0]),b[1],neg(b[1]),b[2],neg(b[2]),zero]
    u = [tuple(int(i==j) for i in range(9)) for j in range(9)]
    O = (0,)*9
    def shift(a,b):
        return tuple((x+y)%5 for x,y in zip(a,b))
    def weight(z,k):
        return total(mul(a,num(i)) for a,i in zip(z,k))
    def insert(out,index,coeff):
        val = add(out.get(index,zero),coeff)
        if val==zero:
            out.pop(index,None)
        else:
            out[index] = val

    def check_example(e,lam):
        h = {O:add(e,neg(total(b))), u[2]:neg(e)}
        for i,bi in enumerate(b):
            h[shift(u[2*i+2],u[2*i+3])] = bi
        def R(poly):
            out = {}
            for k,x in poly.items():
                k1 = shift(k,u[8])
                a = mul(x,weight(D,k))
                insert(out,k1,add(mul(x,weight(V,k)),mul(a,lam)))
                for j,y in h.items():
                    insert(out,shift(k1,j),neg(mul(a,y)))
            return out
        # R^5 stabilizes each span of z1^a y_i, a=0,...,4.
        def compose(M,N):
            return [[total(mul(M[i][k],N[k][j]) for k in range(5))
                     for j in range(5)] for i in range(5)]
        values = [[] for _ in range(5)]
        for i,g in enumerate(u):
            basis = [shift(g,tuple((a*x)%5 for x in u[2])) for a in range(5)]
            rows = []
            for k in basis:
                y = {k:one}
                for _ in range(5):
                    y = R(y)
                expected = {}
                insert(expected,k,add(fpow(weight(V,k),5),fpow(mul(lam,weight(D,k)),5)))
                insert(expected,shift(k,u[2]),mul(e,weight(D,k)))
                assert y == expected
                rows.append([y.get(x,zero) for x in basis])
            for j in range(1,14):
                if j>=9:
                    values[j-9].append(total(rows[0]))
                M2 = compose(rows,rows)
                rows = compose(compose(M2,M2),rows)
        return rank(values)

    for lam in (zero,one):
        for j in [4,3,2,1,0,9,17]:
            e = fpow(t,j)
            if check_example(e,lam)==5:
                print('Lift n=8, p=5, e=t^%d, lambda=%d: rank 5' % (j,lam[0]))
                break
        else:
            raise AssertionError('lifted rank witness not found')



def check_contact(p):
    """Compare pullback by T=2*t+x*z with the old contact bracket.

    Height one in all three variables.  Use ordinary monomials in
    k[x,z,t]/(x^p,z^p,t^p).  Old form is dt+x*dz and the pullback
    of (dT+x*dz-z*dx)/2 is exactly that form.
    """
    from functools import lru_cache

    @lru_cache(None)
    def mono(i,j,k):
        if max(i,j,k) >= p or min(i,j,k) < 0:
            return ()
        return (((i,j,k),1),)

    def add(ans, key, value):
        c = (ans.get(key,0) + value) % p
        if c:
            ans[key] = c
        else:
            ans.pop(key,None)

    @lru_cache(None)
    def pullback(i,j,k):
        # x^i z^j (2t+xz)^k
        d = {}
        for r in range(k+1):
            for key, v in mono(i+r,j+r,k-r):
                add(d,key,v*comb(k,r)*pow(2,k-r,p))
        return tuple(d.items())

    def bracket(a,b,new):
        i,j,k = a
        l,m,n = b
        # For old coordinates X_f=(x*f_t-f_z)d_x+f_x*d_z+(f-x*f_x)d_t.
        coeff = (k*(l+m-2) - n*(i+j-2)) if new else (k*(l-1)+n*(1-i))
        return ((i*m-l*j, (i+l-1,j+m-1,k+n)),(coeff,(i+l,j+m,k+n-1)))

    count = 0
    for a,b in combinations(product(range(p),repeat=3),2):
        diff = {}
        for c,key in bracket(a,b,True):
            if c % p and mono(*key):
                for h,w in pullback(*key):
                    add(diff,h,c*w)
        for u,c in pullback(*a):
            for v,d in pullback(*b):
                for r,key in bracket(u,v,False):
                    if r % p and mono(*key):
                        add(diff,key,-r*c*d)
        assert not diff, (a,b,diff)
        count += 1
    print("Contact coordinates p =",p,"pairs",count)


def check_one_variable():
    """Exhaust the one-variable Darboux obstruction in F5[x]/(x^5)."""
    p = 5
    # sigma=x^(4)dx=x^4/4! dx.  The unit equation for v forces
    # all positive coefficients of v to vanish before the top equation.
    def times(a,b):
        return tuple(sum(a[i]*b[n-i] for i in range(n+1)) % p for n in range(p))
    def deriv(a):
        return tuple((i*a[i]) % p for i in range(1,p))+(0,)
    one = (1,0,0,0,0)
    sigma = (0,0,0,0,4)
    target = (1,0,0,0,4)
    units = [v for v in product(range(p),repeat=p) if v[0]]
    # v'/v must have no term of degree <4. Multiplication by a unit
    # preserves this constraint.
    keep = [v for v in units if not any(deriv(v)[:4])]
    assert len(keep)==4
    solutions = 0
    for coeffs in product(range(p),repeat=4):
        if not coeffs[0]:
            continue
        y = (0,)+coeffs
        y2 = times(y,y)
        dy = deriv(y)
        pull = tuple(4*i%p for i in times(times(y2,y2),dy))
        assert pull == tuple(coeffs[0]**5*i % p for i in sigma)
        difference = tuple((a-b)%p for a,b in zip(pull,sigma))
        for v in keep:
            if deriv(v)==times(v,difference) and times(v,dy)==target:
                solutions += 1
    assert solutions==0
    print("One-variable twisted top-form test p=5: solutions", solutions)




if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    test_koszul()
    for i, h in enumerate([(1,), (2,), (3,), (1, 1), (1, 1, 1), (1, 2)]):
        check_witt(h, 1000 + i)
    check_melikian(1006)
    for args in [(5,(1,1)), (7,(1,1)), (5,(2,1)), (5,(1,2)), (11,(1,1))]:
        check_second_kind(*args)


    for p in (5, 7, 11):
        check_current(p)
    check_obstruction()

    for p,e in [(5,0),(5,1),(5,2),(5,3),(7,2)]:
        check_perturbation(p,e)
    check_lift()

    check_contact(5)
    check_contact(7)
    check_one_variable()
