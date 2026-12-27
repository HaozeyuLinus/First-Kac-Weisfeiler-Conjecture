"""Section 6.1. Ordinary PBW products versus averaged lifts in a balanced current model.
The test does not impose restricted relations. Only the standard library is used.
"""
from functools import lru_cache
from itertools import combinations_with_replacement,combinations
if not __debug__: raise RuntimeError("Enable assertions")

def check(p):
    N=p-1
    # Y_(a,i) = a tensor q^i + c(a,i) z, with c(h,i)=1 and c(e,i)=c(f,i)=0.
    # This gives a balanced coboundary. d stands for d/dq.
    letters=[('z',0)]+[(a,i) for i in reversed(range(p)) for a in 'ehf']+[('d',0)]
    num={v:i for i,v in enumerate(letters)}
    z,d=0,len(letters)-1
    wt=[0]+[N-i for a,i in letters[1:-1]]+[N+1]
    def add(v,u,b=1):
        for w,c in u.items():
            a=(v.get(w,0)+b*c)%p
            if a:v[w]=a
            elif w in v:del v[w]
        return v
    def actual(a,i,c):
        if i<0 or i>=p or not c%p:return {}
        return {num[a,i]:c%p,**({z:(-c)%p} if a=='h' else {})}
    constants={('h','e'):('e',2),('h','f'):('f',-2),('e','f'):('h',1)}
    @lru_cache(None)
    def bracket(u,v):
        if z in (u,v) or u==v:return {}
        a,i=letters[u]; b,j=letters[v]
        if u==d:return actual(b,j-1,j)
        if v==d:return actual(a,i-1,-i)
        if a==b:return {}
        if (a,b) in constants:
            y,c=constants[a,b]
            return actual(y,i+j,c)
        y,c=constants[b,a]
        return actual(y,i+j,-c)
    for a,b,c in combinations(range(d+1),3):
        jac={}
        for i,j,l in ((a,b,c),(b,c,a),(c,a,b)):
            for t,q in bracket(i,j).items():add(jac,bracket(t,l),q)
        assert not jac
    @lru_cache(None)
    def normal(w):
        for i,(a,b) in enumerate(zip(w,w[1:])):
            if a>b:
                h,t=w[:i],w[i+2:]
                out=dict(normal(h+(b,a)+t))
                for c,k in bracket(a,b).items():
                    add(out,normal(h+(c,)+t),k)
                return out
        return {w:1}
    half=pow(2,-1,p)
    @lru_cache(None)
    def lift(w):
        return add(add({},normal(w),half),normal(w[::-1]),half)
    def mul(a,b):
        o={}
        for u,i in a.items():
            for v,j in b.items():add(o,normal(u+v),i*j)
        return o
    def expected(a,b):
        out={}
        for i,u in enumerate(a):
            for j,v in enumerate(b):
                rest=a[:i]+a[i+1:]+b[:j]+b[j+1:]
                for c,h in bracket(u,v).items():
                    add(out,lift(tuple(sorted(rest+(c,)))),h)
        return out
    terms=[(i,) for i in range(1,d+1)]+list(combinations_with_replacement(range(1,d),2))
    x,y=num['h',0],num['e',N]
    a,b=(x,),tuple(sorted((x,y)))
    A,B=lift(a),lift(b)
    assert add(add(add({},mul(A,B),half),mul(B,A),half),lift(tuple(sorted(a+b))),-1)=={(y,):p-1}
    a=(x,x)
    A=lift(a)
    assert add(add(mul(A,B),mul(B,A),-1),expected(a,b),-1)=={(y,):p-4}
    print("  explicit boundary errors -y and -4y verified")
    total=sym=comm=external=at2=at3=0
    for a,b in combinations_with_replacement(terms,2):
        weight=sum(wt[i] for i in a+b)
        ext=(d in a+b)
        if weight>3*N:continue
        A,B=lift(a),lift(b)
        AB,BA=mul(A,B),mul(B,A)
        total+=1
        if not ext and weight<=2*N:
            diff=add(add(add({},AB,half),BA,half),lift(tuple(sorted(a+b))),-1)
            if weight<2*N:
                assert not diff,(a,b,diff)
                sym+=1
            else:
                at2+=bool(diff)
        diff=add(add(dict(AB),BA,-1),expected(a,b),-1)
        if weight<3*N:
            assert not diff,(a,b,diff)
            comm+=1
            external+=ext
        elif not ext:at3+=bool(diff)
    print("p=%d N=%d monomials=%d tested pairs=%d"%(p,N,len(terms),total))
    print("  below 2N: %d symmetric products, below 3N: %d commutators (%d involving d)"%(sym,comm,external))
    print("  nonzero errors at equality among current pairs: 2N -> %d, 3N -> %d"%(at2,at3))
    assert sym and comm and external and at2 and at3

for p in (5,7):check(p)

