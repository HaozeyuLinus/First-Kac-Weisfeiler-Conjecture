"""Finite tests of the single perturbation in section 12 and finite t-division in section 13.
Uses only Python standard library. All computations are in prime fields.
"""
from itertools import product, combinations_with_replacement
from math import comb
from functools import lru_cache

if not __debug__:
    raise RuntimeError("Please enable assertions")


def add(a,b,k,p):
    for key,c in b.items():
        a[key]=(a.get(key,0)+k*c)%p
        if not a[key]:
            del a[key]
    return a


def apply(op,v,p):
    out={}
    for i,c in v.items():
        add(out,op(i),c,p)
    return out


def power(op,n,p):
    """Apply operator powers by composing columns, with exact sparse memoization."""
    @lru_cache(None)
    def column(j,k):
        if not k:return {j:1}
        if k==1:return op(j)
        return apply(lambda i:column(i,k-k//2),column(j,k//2),p)
    return lambda j:column(j,n)


def perturbation(p,e,d):
    """Truncated coordinates z_1,...,z_e,w_1,...,w_d. The commuting frame
    consists of the odometer D and its p-powers, and (1+w_i)d/dw_i.
    Pairing on functions given by the top coefficient against prod(1+w_i)^-1.
    On a weight mu, X_g acts by multiplication by sum mu_i Delta_i(g).
    """
    a=e+d
    q=p**e
    all_terms=list(product(range(p),repeat=a))
    zero=(0,)*a
    ev=[tuple(int(i==j) for i in range(a)) for j in range(a)]
    def mul(x,y):
        out={}
        for k,b in x.items():
            for h,c in y.items():
                j=tuple(v+w for v,w in zip(k,h))
                if max(j)<p:
                    add(out,{j:c},b,p)
        return out
    def D(k):
        for i in range(e):
            if k[i]:
                return {(p-1,)*i+(k[i]-1,)+k[i+1:]:k[i]}
        return {}
    def delta(j):
        if j<e:return power(D,p**j,p)
        def op(k):
            if not k[j]:return {}
            h=k[:j]+(k[j]-1,)+k[j+1:]
            return {h:k[j],k:k[j]}
        return op
    frame=[delta(j) for j in range(a)]
    def integral(x):
        return sum(c*(-1)**sum(k[e:]) for k,c in x.items()
                   if all(u==p-1 for u in k[:e]))%p
    g0={(p-1,)*e+(0,)*d:pow(-1,e,p)}
    assert apply(power(D,q-1,p),g0,p)=={zero:1}
    assert all(not power_D(k) for power_D in [power(D,q,p)] for k in all_terms)
    f0={tuple(2*t for t in ev[i]):pow(2,-1,p) for i in range(e,a)}
    top={(0,)*e+(p-1,)*d:1}
    c=integral(mul(g0,f0))*pow(integral(mul(g0,top)),-1,p)%p
    assert c!=0
    f=add(dict(f0),top,-c,p)
    g=mul(g0,f)
    assert integral(g)==0 and not apply(D,f,p)
    assert apply(power(D,q-1,p),g,p)==f
    assert min(map(sum,g))==e*(p-1)+2
    for i,op in enumerate(frame):
        for j,op2 in enumerate(frame):
            der=apply(op,apply(op2,f,p),p)
            assert der.get(zero,0)==int(i==j and i>=e)
            if i<e:assert not der
    def m_grad(u,mu):
        out={}
        for x,op in zip(mu,frame):
            if x:add(out,apply(op,u,p),x,p)
        return out
    weights=list(ev)
    if a>1:weights.append((1,)*a)
    for mu in weights:
        lam=sum(mu)%p
        mg,mf=m_grad(g,mu),m_grad(f,mu)
        s=2
        def perturbed(k):
            w=add(D(k),{k:1},lam,p)
            return add(w,mul(mg,{k:1}),s,p)
        A=power(perturbed,q,p)
        B=power(A,p,p)
        for j in all_terms:
            assert A(j)==add(add({},{j:1},lam,p),mul(mf,{j:1}),s,p)
            assert B(j)==add({},{j:1},lam,p)
    print("Sec12 p=%d e=%d d=%d dim=%d correction=%d Hessian rank=%d power columns=%d"%
          (p,e,d,len(all_terms),c,d,len(all_terms)*len(weights)))


def rank(columns,p):
    pivots={}
    for col in columns:
        while col:
            j=min(col)
            if j not in pivots:
                pivots[j]=add({},col,pow(col[j],-1,p),p)
                break
            add(col,pivots[j],-col[j],p)
    return len(pivots)


def saturation(p,r,d):
    """Weyl algebra with [u_i,u_j]=(-1)^i t for i+j=r-1, zero otherwise.
    The derivation delta(u_i)=u_{i-1} has a Jordan block of even length r.
    Ordered PBW multiplication gives exactly one possible lower term.
    Compute ranks after truncation modulo t^s. A zero-rank-increment or
    a larger-than-expected increment would contradict the asserted identity.
    """
    assert r%2==0 and r<=p
    terms=[mon for l in range(d+1) for mon in combinations_with_replacement(range(r),l)]
    indices={m:i for i,m in enumerate(terms)}
    n=len(terms)
    assert n==comb(d+r,r)
    images=[]
    for m in terms:
        out={}
        for j,u in enumerate(m):
            if not u:continue
            y=tuple(sorted(m[:j]+(u-1,)+m[j+1:]))
            add(out,{(0,indices[y]):1},1,p)
            # Move the new u_{i-1} left through preceding u_i factors.
            for k in range(j-1,-1,-1):
                if m[k]!=u:break
                if u+u-1==r-1:
                    add(out,{(1,indices[m[:k]+m[k+1:j]+m[j+1:]]):1},(-1)**u,p)
        images.append(out)
    def columns(s):
        for level in range(s):
            for col in images:
                yield {(level+e)*n+j:b for (e,j),b in col.items() if level+e<s}
    assert any(e for w in images for e,j in w)
    ranks=[rank(columns(s),p) for s in range(1,7)]
    assert ranks==[i*ranks[0] for i in range(1,7)]
    print("Sec13 p=%d block=%d PBW degree<=%d dim=%d ranks mod t,...,t^6 ="%(p,r,d,n),ranks)


if __name__=="__main__":
    for args in [(5,0,1),(5,0,2),(5,1,1),(5,1,2),(5,2,1),(5,2,2),(5,3,1),
                 (7,0,1),(7,1,1),(7,1,2),(7,2,1),(11,0,1),(11,1,1)]:
        perturbation(*args)
    for args in [(5,2,15),(5,4,11),(7,4,9),(7,6,8),(11,2,24)]:
        saturation(*args)
