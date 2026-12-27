"""Two-variable verification of the quadratic residue of Proposition 6.2.

O=F_p[q,y]/(q^p,y^p), V=d/dq+q^(p-1)d/dy, W=d/dy.
Extend sl_2 tensor O by the central cocycle tr(st)*top(g*V(f)),
then adjoin V and W. The central parameter is 1 and eta=0.
Compare mixed Jacobson terms in the polynomial Poisson algebra
before specializing the positive modes, not in a quotient by them.
All checks are over F_p. The script uses only the standard library.
"""
from math import factorial
from itertools import product
from functools import lru_cache
if not __debug__:
    raise RuntimeError("Assertions must be enabled")

def check(p,prune=False):
    a=(p-1)//2
    # Current variables are triples (q-degree,y-degree,e/h/f-index).
    # Polynomials are sparse dictionaries with tuples of sorted factors as keys.
    sl={(0,1):(0,-2),(0,2):(1,1),(1,2):(2,-2)}
    metric={(0,2):1,(2,0):1,(1,1):2}
    def add(u,key,c):
        n=(u.get(key,0)+c)%p
        if n:
            u[key]=n
        else:
            u.pop(key,None)
    def linear(u,v,c):
        for k,t in v.items():
            add(u,k,c*t)
    def V(u):
        i,j,s=u
        if i:
            return ((i-1,j,s),i)
        if j:
            return ((p-1,j-1,s),j)
        return None
    def bracket(u,v):
        i,j,s=u
        k,l,t=v
        ans={}
        if i+k<p and j+l<p and s!=t:
            h,z=sl[min(s,t),max(s,t)]
            add(ans,((i+k,j+l,h),),z if s<t else -z)
        m=metric.get((s,t),0)
        if m and V(u):
            (r,w,_),c=V(u)
            if r+k==p-1 and w+l==p-1:
                add(ans,(),c*m)
        return ans
    letters=list(product(range(p),range(p),range(3)))
    U=[t for t in letters if not t[0]]
    for u in letters:
        w,c=u,1
        for j in range(p):
            pair=V(w)
            if pair is None:
                c=0
                break
            w,f=pair
            c=c*f%p
        assert c==(-u[1])%p and (not c or w==(u[0],u[1]-1,u[2]))
    for u,v in product(letters,repeat=2):
        b=bracket(u,v)
        linear(b,bracket(v,u),1)
        assert not b
    def cas(i):
        acc={}
        for j,s in product(range(p),range(3)):
            x=(i,j,s)
            y=(i,p-1-j,2-s)
            add(acc,tuple(sorted((x,y))),pow(2*metric[s,2-s],-1,p))
        return acc
    Q,C=cas(a),cas(0)

    def act(f,G):
        out={}
        for term,b in G.items():
            for k,x in enumerate(term):
                rest=term[:k]+term[k+1:]
                for word,d in f(x).items():
                    add(out,tuple(sorted(rest+word)),b*d)
        return out
    def byV(x):
        t=V(x)
        return {(t[0],):t[1]} if t else {}
    def action_of(G):
        @lru_cache(None)
        def on_x(x):
            return act(lambda z:bracket(z,x),G)
        return on_x
    byQ=action_of(Q)
    byC=action_of(C)
    def at_zero(H):
        return {w:v for w,v in H.items() if all(z[0]==0 for z in w)}
    for u in letters:
        if u[0]>a:
            res=byV(u)
            linear(res,byQ(u),1)
            assert all(len(w)==1 and w[0][0]>a for w in res)
    # Compute (ad(V+tQ))^(p-1) Q in commuting polynomial coordinates.
    A=[Q]
    sizes=[]
    for j in range(1,p):
        B=[{} for _ in range(j+1)]
        for i,G in enumerate(A):
            linear(B[i],act(byV,G),1)
            linear(B[i+1],act(byQ,G),1)
        if prune:
            # Every V lowers total q-degree by at most one. For ad Q a
            # central contraction replaces mode a+1 by a, and a current
            # contraction adds 2a. Discard only unreachable degrees.
            B=[{w:c for w,c in H.items() if sum(t[0] for t in w)<=p-1-j} for H in B]
        A=B
        sizes.append(sum(len(g) for g in A))
    mixed={}
    for i in range(1,p):
        linear(mixed,A[i-1],pow(i,-1,p))
    value=at_zero(mixed)
    mu=factorial(p-1)%p
    assert value and value==at_zero(A[0])
    assert all(not at_zero(g) for g in A[1:])
    assert value=={w:(mu*c)%p for w,c in C.items()}
    # No scalar or linear residue in this test. D_V^p on U0 is zero
    # after reduction. It agrees with ad(-W)+mu D_C on the reduced U0.
    nonzero=0
    for u in U:
        i,j,s=u
        t=byC(u).copy()
        assert all(z[0]==0 for word in t for z in word)
        W={((0,j-1,s),):j} if j else {}
        assert not at_zero(byV(u)) and not at_zero(byQ(u))
        check_term={}
        linear(check_term,t,mu)
        linear(check_term,W,-1)
        assert not check_term
        if W:
            nonzero+=1
    assert nonzero==3*(p-1)
    print('two-variable current p =',p,'prune =',prune,'mu =',mu,'expansion sizes =',sizes,
          'Casimir monomials =',len(value),'generators needing correction =',nonzero)

if __name__=='__main__':
    for p in (5,7):
        check(p)
    for p in (5,7,11,13):
        check(p,True)
