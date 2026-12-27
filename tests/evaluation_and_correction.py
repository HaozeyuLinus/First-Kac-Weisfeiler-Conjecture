"""Deterministic checks for the English manuscript. Python 3.9+, stdlib.
These are finite examples. Run without -O.
"""
from functools import lru_cache
from itertools import product, combinations
from math import factorial
if not __debug__:
    raise RuntimeError("Assertions must be enabled")

def add(out, src, p, scale=1):
    for k, v in src.items():
        a=(out.get(k,0)+scale*v)%p
        if a:
            out[k]=a
        elif k in out:
            del out[k]
    return out

def one(x):
    return {x:1}

def linear(f,v,p):
    ans={}
    for k,vk in v.items():
        add(ans,f(k),p,vk)
    return ans

def partitions(n):
    if n==0:
        yield ()
        return
    for t in partitions(n-1):
        yield t+((n-1,),)
        for j,r in enumerate(t):
            yield t[:j]+(r+(n-1,),)+t[j+1:]

def check_evaluation(p):
    """[h,e]=e. ell(h^a e^b) is allowed to be nonzero for b divisible by p."""
    @lru_cache(None)
    def ell(s):
        # e^b h=(h-b)e^b
        b=0
        t={0:1}
        for v in s:
            if v=='e':
                b+=1
            else:
                t=add({i+1:c for i,c in t.items()},t,p,-b)
        return (sum((i+2*b+2)*v for i,v in t.items())%p if b%p==0 else 0)
    @lru_cache(None)
    def lam(s):
        out={}
        for parts in partitions(len(s)):
            value=1
            for block in parts:
                value*=ell(''.join(s[i] for i in block))
            add(out,{len(s)-len(parts):value},p)
        return out
    count=0
    for d in range(7):
        for chars in product('he',repeat=d):
            s=''.join(chars)
            f=lam(s)
            assert f.get(0,0)==(pow(3,d,p) if 'e' not in s else 0)
            assert not add({},f,p,s.count('e'))
            for j in range(d-1):
                if s[j:j+2]!='he':
                    continue
                rev=lam(s[:j]+'eh'+s[j+2:])
                small=lam(s[:j]+'e'+s[j+2:])
                assert add(dict(f),rev,p,-1)=={a+1:b for a,b in small.items()}
                count+=1
    print('partition evaluation p =',p,'adjacent relations =',count)

def check_non_splitting(p):
    """Apply three actual gl actions, with an unused letter."""
    def E(w,i,j):
        return [w[:t]+(i,)+w[t+1:] for t,s in enumerate(w) if s==j]
    steps=0
    reachable={tuple(range(p))}
    queue=list(reachable)
    while queue:
        w=queue.pop()
        for i,j in combinations(range(p),2):
            z=[w]
            for r,s in ((p,i),(i,j),(j,p)):
                z=[q for t in z for q in E(t,r,s)]
                assert len(z)==1
            assert z[0]==tuple(j if a==i else i if a==j else a for a in w)
            if z[0] not in reachable:
                reachable.add(z[0])
                queue.append(z[0])
            steps+=1
    assert len(reachable)==factorial(p) and len(reachable)%p==0
    print('tensor obstruction p =',p,'orbit =',len(reachable),'transpositions =',steps)

def check_hamiltonian(p,outer):
    """I=H(2;1)^(2), F=dx wedge dy, i_Xf F=df, B=top coefficient of fg.
    A: R=E=d/dx+x^(p-1)d/dy, omega=B(R-,-), [E,u]=Ru, P(T)=T+T^p.
    B: R=ad(x^2), E=x^(p-1)d/dy, V=x d/dx, [E,V]=E, chi=B(x^2,-) on I.
    Here P(T)=T is deliberately redundant, to test nonzero sigma.
    """
    I=tuple(q for q in product(range(p),repeat=2) if q not in ((0,0),(p-1,p-1)))
    basis=set(I)
    E,V='E','V'
    ambient=I+((E,) if outer else (E,V))
    def dual(i):
        return (p-1-i[0],p-1-i[1])
    def mon(a,b,c):
        return {(a,b):c%p} if c%p and (a,b) in basis else {}
    def ham(u,v):
        a,b=u
        c,d=v
        return mon(a+c-1,b+d-1,b*c-a*d)
    @lru_cache(None)
    def op(u):
        a,b=u
        return add(mon(a-1,b,a if outer else 0),mon(a+p-1,b-1,b),p)
    @lru_cache(None)
    def R(u):
        return op(u) if outer else ham((2,0),u)
    def iterate(f,v,n):
        for _ in range(n):
            v=linear(f,v,p)
        return v
    def Rpow(u,n):
        return iterate(R,one(u),n)
    @lru_cache(None)
    def br(u,v):
        if u==v:
            return {}
        if u in basis and v in basis:
            return ham(u,v)
        if u==E:
            return one(E) if v==V else op(v)
        if u==V:
            return {E:p-1} if v==E else mon(*v,v[0]-1)
        return add({},br(v,u),p,-1)
    @lru_cache(None)
    def scalar(u,v):
        if outer:
            return R(u).get(dual(v),0) if u in basis and v in basis else 0
        return br(u,v).get(dual((2,0)),0)
    def beta(v):
        return (-3 if v==V else 0)%p
    def sigma(v):
        return 3 if v==E and not outer else 0
    def w(v):
        return {dual(i):scalar(v,i) for i in I if scalar(v,i)}
    def apply_scalar(f,t):
        return sum(c*f(a) for a,c in t.items())%p
    def bracket(a,b):
        return linear(lambda u:linear(lambda v:br(u,v),b,p),a,p)
    def sigma_map(v):
        return apply_scalar(sigma,v)
    @lru_cache(None)
    def W(v):
        ans=w(v)
        if outer:
            add(ans,iterate(R,ans,p-1),p)
        return ans
    def D(v):
        return add(dict(br(E,v)),W(v),p,-1)
    def theta(v,u):
        return add(bracket(v,one(u)),R(u),p,-sigma_map(v))
    def corr(u):
        return add(dict(op(u)),W(u),p,-1)

    for i in I:
        assert w(i)==R(i)
        if outer:
            a,b=i
            assert Rpow(i,p)==mon(a,b-1,-b)
        else:
            assert not Rpow(i,p)
    assert any(Rpow(i,p) for i in I)==outer
    triples=0
    for u,v in product(ambient,repeat=2):
        assert add(dict(br(u,v)),br(v,u),p)=={}
        assert (scalar(u,v)+scalar(v,u))%p==0
        if u==v:
            assert not br(u,v) and not scalar(u,v)
    for u,v,z in combinations(ambient,3):
        total={}
        center=0
        for a,b,c in ((u,v,z),(v,z,u),(z,u,v)):
            add(total,bracket(br(a,b),one(c)),p)
            center+=apply_scalar(lambda t:scalar(t,c),br(a,b))
        assert not total and center%p==0
        triples+=1
    # Check restrictability using pth adjoints on basis generators.
    def full(u,v):
        return add(dict(br(u,v)),{'central':scalar(u,v)},p)
    def ad(u,v):
        return linear(lambda a:{} if a=='central' else full(u,a),v,p)
    for u,v in product(ambient,repeat=2):
        res=iterate(lambda a:ad(u,one(a)),one(v),p)
        target=full(u,v) if u==V or u==(1,1) else {}
        if u==E and outer:
            target=full((1,0),v)
        assert res==target,(p,outer,u,v,res,target)
    # Work before reordering, comparing tensor coefficients in delta_v(q).
    inv2=pow(2,-1,p)
    quad={(i,dual(i)):inv2 for i in I}
    for v in ambient:
        assert scalar(E,v)==0
        quad1,lin={},{}
        for (a,b),f in quad.items():
            add(quad1,{(z,b):c for z,c in br(v,a).items()},p,f)
            add(quad1,{(a,z):c for z,c in br(v,b).items()},p,f)
            add(lin,{a:scalar(v,b)},p,f)
            add(lin,{b:scalar(v,a)},p,f)
        assert quad1==add({},quad,p,beta(v)) and lin==w(v)
        def dq(v):
            return {} if v=='q' else add(add({},w(v),p,-1),{'q':-beta(v)},p)
        def Y(t):
            return add(dict(t),{'q':sigma_map(t)},p)
        action=add(dict(br(E,v)),dq(v),p)
        if outer:
            add(action,iterate(dq,one(v),p),p)
        assert action==Y(D(v))
        assert (sigma_map(br(E,v))+beta(v))%p==0
        assert not sigma_map(linear(D,D(v),p))
        assert not iterate(D,one(v),p)
        for u in I:
            left=theta(D(v),u)
            right=linear(corr,theta(one(v),u),p)
            add(right,linear(lambda t:theta(one(v),t),corr(u),p),p,-1)
            assert left==right
    print('Hamiltonian',('outer' if outer else 'conformal'),'p =',p,
          'dim I =',len(I),'Jacobi triples =',triples,'theta pairs =',len(I)*len(ambient))

if __name__=='__main__':
    for p in (2,3,5,7):
        check_evaluation(p)
        check_non_splitting(p)
    for p in (5,7,11):
        for outer in (True,False):
            check_hamiltonian(p,outer)
