"""Independent finite-field diagnostics of Sections 7 and 8.

Run with OPENBLAS_NUM_THREADS=1 python check_wkm.py. Uses only NumPy and
stdlib. Restriction to finite-field points gives examples, not genericity.
"""
import numpy as np
from itertools import product
from math import comb

p = 5
rng = np.random.default_rng(917813)


def nullrows(x):
    x = np.array(x.T % p, dtype=np.int16)
    n, m = x.shape
    lead = []
    free = []
    for j in range(m):
        i = len(lead)
        nz = np.flatnonzero(x[i:, j])
        if nz.size == 0:
            free.append(j)
            continue
        pivot = i + nz[0]
        x[[i, pivot]] = x[[pivot, i]]
        x[i, j:] = (x[i, j:] * pow(int(x[i,j]), -1, p)) % p
        elim = np.flatnonzero(x[:, j])
        elim = elim[elim != i]
        x[elim, j:] = (x[elim, j:] - x[elim, j:j+1] * x[i, j:]) % p
        lead.append(j)
    z = np.zeros((len(free), m), dtype=np.int16)
    z[:,free] = np.eye(len(free), dtype=np.int16)
    z[:,lead] = -x[:len(lead),free].T % p
    return z


def rank(rows):
    arr = np.array(rows)
    return len(rows) - len(nullrows(arr.reshape(len(rows), -1)))


def prod(a, b):
    # All entries are in {0,1,2,3,4} and sizes below 1000, hence exact.
    return np.array(np.matmul(np.asarray(a,float),np.asarray(b,float)),dtype=np.int32) % p


def fifth(y):
    yy = prod(y, y)
    return prod(prod(yy, yy), y)


class DP:
    def __init__(self, heights):
        self.heights = heights
        qs = [p ** r for r in heights]
        self.n = len(qs)
        mons = list(product(*(range(q) for q in qs)))
        self.d = len(mons)
        d = self.d
        indices = {a:i for i,a in enumerate(mons)}
        self.const = np.zeros(d, dtype=np.int32)
        self.const[0] = 1
        self.x = []
        self.partials, self.extras = [], []
        for i, r in enumerate(heights):
            e = tuple(int(j==i) for j in range(self.n))
            self.x.append(indices[e])
            for j in range(r):
                y = np.zeros((d,d),dtype=np.int32)
                for b, mon in enumerate(mons):
                    a = tuple(t-s*(p**j) for t,s in zip(mon,e))
                    if a in indices:
                        y[indices[a],b] = 1
                (self.partials if j==0 else self.extras).append(y)
        self.prod = np.zeros((d,d),dtype=np.int32)
        self.coeff = np.zeros((d,d),dtype=np.int32)
        for i, a in enumerate(mons):
            for j, b in enumerate(mons):
                c = tuple(s+t for s,t in zip(a,b))
                if c not in indices: continue
                z = 1
                for u,v in zip(a,c): z *= comb(v,u)
                self.prod[i,j] = indices[c]
                self.coeff[i,j] = z % p
        i,j = np.nonzero(self.coeff)
        self.mult_data = i,j,self.prod[i,j],self.coeff[i,j]

    def left(self, u):
        i,j,k,c = self.mult_data
        mat = np.zeros((self.d,self.d), dtype=np.int32)
        mat[k,j] = u[i]*c % p
        return mat

    def pair(self, u):
        return u[self.prod]*self.coeff % p


def power_check(h):
    for y in h:
        for z in h:
            assert not np.any((prod(y,z) - prod(z,y)) % p)
    hp = [fifth(y) for y in h]
    hpp = [fifth(y) for y in hp]
    a, b, c = rank(h), rank(hp), rank(hpp)
    assert a == len(h)
    assert rank(h + hp) == a
    assert rank(hp + hpp) == b
    return a,b,c


def witt(heights):
    a = DP(heights)
    d,n = a.d,a.n
    m = n//2
    expect = p**m if n%2 else 2*p**(m-1)
    p_rank = sum(heights) - m + int(n%2==0)
    for trial in range(1,16):
        xi = rng.integers(p,size=(n,d),dtype=np.int32)
        m0 = np.block([[prod(a.pair(xi[j]),a.partials[i]) for j in range(n)] for i in range(n)])
        mat = (m0-m0.T)%p
        full = np.vstack([mat] + [np.hstack([xi[j]@y for j in range(n)]) for y in a.extras]) %p
        assert not np.any((mat+mat.T)%p)
        h = nullrows(full)
        ip = len(nullrows(mat))
        assert ip>=expect
        if ip != expect or len(h) != ip + len(a.extras): continue
        basis = [sum(prod(a.left(c[i*d:(i+1)*d]),a.partials[i]) for i in range(n))
                 + sum(t*y for t,y in zip(c[n*d:],a.extras)) for c in h]
        vals = power_check(basis)
        if vals[1:] == (p_rank,p_rank):
            print(f'W{heights} trial {trial}: dim h={ip}, (dim H,r5,r25)={vals}')
            return
    raise ValueError(heights)


def contact(heights):
    a = DP(heights)
    d,n = a.d,a.n
    assert n==3
    dx,dz,dt = a.partials
    x = a.left(np.eye(d,dtype=np.int32)[a.x[0]])
    xf_t = (np.eye(d,dtype=np.int32) - prod(x,dx))%p
    xf_x = (prod(x,dt)-dz)%p
    xf_z = dx
    for trial in range(1,16):
        xi = rng.integers(p,size=d,dtype=np.int32)
        u = a.pair(xi)
        mat = (prod(prod(xf_t.T,u),dt) + prod(prod(xf_x.T,u),dx) + prod(prod(xf_z.T,u),dz) - prod(dt.T,u))%p
        assert not np.any((mat+mat.T)%p)
        full = np.vstack([mat]+[xi@y for y in a.extras])%p
        h = nullrows(full)
        basis = [sum(prod(a.left(prod(v,c[:d])),y) for v,y in [(xf_t,dt),(xf_x,dx),(xf_z,dz)])
                 +sum(t*y for t,y in zip(c[d:],a.extras)) for c in h]
        if len(h)>30: continue
        vals = power_check(basis)
        if vals[1:] == (sum(heights)-1,)*2:
            print(f'K{heights} trial {trial}: dim h={len(nullrows(mat))}, (dim H,r5,r25)={vals}')
            return
    raise ValueError(heights)


def melikian(heights):
    a = DP(heights)
    d = a.d
    dx,dz = a.partials
    left = a.left
    der = a.partials

    def action(x):
        # Bases ordered W1, W2, A, tilde W1, tilde W2
        h,j,f,s,t = x.reshape(5,d)
        z = np.zeros((d,d),dtype=np.int32)
        operator = np.tile(z,(5,5))
        def add(i,j,b):
            operator[d*i:d*(i+1),d*j:d*(j+1)] += b
        e = (prod(left(h),dx) + prod(left(j),dz))%p
        div = left((dx@h + dz@j)%p)
        for i,g in enumerate([h,j]):
            add(i,i,e)
            add(i+3,i+3,e+2*div)
            for l in [0,1]:
                add(i,l,-left(der[l]@g))
                add(i+3,l+3,-left(der[l]@g))
        add(2,2,e-2*div)
        for i in [0,1]:
            add(2,i,-left(der[i]@f)+2*prod(left(f),der[i]))
            add(i,i+3,left(f))
        add(3,2,2*(left(dz@f)-prod(left(f),dz)))
        add(4,2,2*(prod(left(f),dx)-left(dx@f)))
        et = (prod(left(s),dx)+prod(left(t),dz))%p
        for i,g in enumerate([s,t]):
            add(i+3,i,et)
            for l in [0,1]:
                add(i+3,l,-left(der[l]@g)-2*prod(left(g),der[l]))
            add(i,2,-left(g))
        add(2,3,-left(t))
        add(2,4,left(s))
        return operator %p

    nb = sum(heights)
    extra = [np.kron(np.eye(5,dtype=np.int32),y) for y in a.extras]
    for trial in range(1,16):
        x = rng.integers(p,size=5*d,dtype=np.int32)
        y = rng.integers(p,size=5*d,dtype=np.int32)
        u,v = action(x), action(y)
        assert not np.any((u@y+v@x)%p)
        assert not np.any((prod(u,v)-prod(v,u)-action((u@y)%p))%p)
        # Matrix of the evaluation map D -> D(x) on I plus higher partials.
        mat = np.column_stack([-u]+[q@x for q in extra])%p
        h = nullrows(mat.T)
        assert len(h)>=nb+1
        if len(h) != nb+1:continue
        w = [u]
        for j in range(nb+1):w.append(fifth(w[-1]))
        ranks = rank(w[:nb+1]), rank(w[2:])
        if ranks==(nb+1,nb) and rank(h[:,5*d:])==len(extra):
            print(f'M{heights} trial {trial}: dim C_I={len(h)-len(extra)}, dim C_P={len(h)}, ranks(X..X_N, X_2..X_(N+1))={ranks}')
            return
    raise ValueError(heights)


if __name__=='__main__':
    for r in [(2,), (3,), (1,1), (1,2), (1,1,1)]:witt(r)
    for r in [(1,1,1),(1,1,2)]:contact(r)
    for r in [(1,1),(1,2)]:melikian(r)
