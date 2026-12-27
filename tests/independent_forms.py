"""Independent finite tests of the formulas in §§9--11. Python 3.10+, no dependencies."""
from math import comb, prod
from random import Random
from functools import lru_cache
from itertools import product

def sparse_add(to,k,a):
    z=(to.get(k,0)+a)%p
    if z: to[k]=z
    elif k in to: del to[k]

def scale(d,b):
    return {k:v*b%p for k,v in d.items() if v*b%p}

def plus(*args):
    y={}
    for d in args:
        for k,v in d.items(): sparse_add(y,k,v)
    return y

def dp_mul(a,b):
    d={}
    for i,v in a.items():
        for j,w in b.items():
            k=tuple(x+y for x,y in zip(i,j))
            if all(z<q for z,q in zip(k,Q)):
                sparse_add(d,k,v*w*prod(comb(z,x) for z,x in zip(k,i)))
    return d

def deriv(a,i):
    return {m[:i]+(m[i]-1,)+m[i+1:]:v for m,v in a.items() if m[i]>0}

def unit(i,d=1):
    return {tuple(d if j==i else 0 for j in range(len(Q))):1}

def shear():
    global p,Q
    for p,ri,rj in [(5,1,2),(5,1,3),(5,2,3),(7,1,2)]:
        Q=(p**ri,p**rj)
        H=Q[1]//Q[0]
        c=p-2
        phi=lambda a: {(a-l,H*l):pow(c,l,p) for l in range(a+1)}
        phi_x=phi(1)
        for a in range(1,Q[0]):
            for i in [0,1]:
                assert deriv(phi(a),i)==dp_mul(phi(a-1),deriv(phi_x,i))
            for b in range(1,Q[0]):
                ref=scale(phi(a+b),comb(a+b,a)) if a+b<Q[0] else {}
                assert dp_mul(phi(a),phi(b))==ref
        b=2
        theta=scale(phi(Q[0]-1),b)
        for i in [0,1]:
            theta_i=dp_mul(theta,deriv(phi_x,i))
            prop=b if i==0 else (b*pow(c,Q[0],p))%p
            for v in [{(0,0):1},unit(i),unit(1-i),unit(1-i,Q[1-i]-1)]:
                z=v
                for j in range(Q[i]):
                    z=plus(deriv(z,i),dp_mul(z,theta_i))
                assert z==scale(v,prop)
        print(f"§9.1 p={p} q={Q} h={H}: multiplication, both partials, twist powers passed")

def nonisotropic_example():
    global p,Q
    # Ordinary polynomials with u^5=v^5=0. The remaining pair has toral
    # directions dlog(1+x), dlog(1+y), so only the (u,v) factor is needed.
    p=5; Q=(p,p)
    def mul(a,b):
        c={}
        for (i,j),x in a.items():
            for (k,l),y in b.items():
                if i+k<p and j+l<p: sparse_add(c,(i+k,j+l),x*y)
        return c
    def diff(a,d):
        return {(i-(d==0),j-(d==1)):v*(i,j)[d]%p for (i,j),v in a.items() if (i,j)[d]}
    H={(0,0):1,(1,0):1,(0,1):1,(1,1):1}
    omega={(i,j):(-1)**(i+j)%p for i,j in product(range(p),repeat=2)}
    assert mul(H,omega)=={(0,0):1}
    evaluated=[]
    for t in range(p):
        g=plus({(1,1):1},{(0,1):t},{(4,4):t-1})
        assert (4,4) not in mul(g,omega)
        Xu=mul(H,diff(g,1)); Xv=scale(mul(H,diff(g,0)),-1)
        z={(1,0):1}
        for j in range(p**4):
            z=plus(mul(diff(z,0),Xu),mul(diff(z,1),Xv))
        evaluated.append(z.get((0,0),0))
        print(f"§10.1 noncoisotropic H example p={p}, n=4, t={t}: X_g^625(u)(0)={z.get((0,0),0)}")


    assert evaluated==[0,0,2,3,4]
    # Differentiate the iteration with respect to t at 0. This checks
    # the asserted first-order coefficient without evaluating t first.
    g0=plus({(1,1):1},{(4,4):-1})
    g1={(0,1):1,(4,4):1}
    def apply(g,z):
        return mul(H,plus(mul(diff(g,1),diff(z,0)),scale(mul(diff(g,0),diff(z,1)),-1)))
    z,dz={(1,0):1},{}
    for j in range(p**4):
        z,dz=apply(g0,z),plus(apply(g0,dz),apply(g1,z))
    assert dz.get((0,0),0)==1
    print("§10.1 formal coefficient [t] X_g^625(u)(0)=1")

def exceptional_pair_tests():
    global p,Q
    # F=sum_i (dx_i-x_i theta) wedge dy_i, theta=b*x_1^(q_1-1)dx_1
    for p,r in [(5,[1]*8),(5,[2,1,1,1,1,2,1,1]),(7,[1,2,1,1,1,2,2,1,1,1,1,2])]:
        Q=tuple(p**ri for ri in r)
        m=len(Q)//2; assert (m+1)%p==0
        theta=scale(unit(0,Q[0]-1),2)
        tau=tuple(q-1 for q in Q)
        W={tau:1}
        def field(f):
            # Solve i_X F=df-f theta in the frame dual to dx_i-x_i theta, dy_i.
            y=[deriv(f,m+i) for i in range(m)]
            z=[scale(deriv(f,i),-1) for i in range(m)]
            z[0]=plus(z[0],dp_mul(theta,f))
            th=dp_mul(theta,y[0])
            for i in range(1,m):
                z[0]=plus(z[0],scale(dp_mul(theta,dp_mul(unit(i),deriv(f,i))),-1))
                y[i]=plus(y[i],dp_mul(th,unit(i)))
            return y+z, th
        def bracket(f,g):
            X,c=field(f)
            return plus(scale(dp_mul(c,g),-1),*(dp_mul(a,deriv(g,i)) for i,a in enumerate(X)))
        for j in range(2*m):
            jp=(j+m)%(2*m)
            f=unit(jp,3)
            g={tuple(0 if i==j else k-2 if i==jp else k for i,k in enumerate(tau)):1}
            assert not bracket(W,f) and not bracket(W,g)
            assert not bracket(f,g) and not bracket(g,f)
            X,c=field(f)
            vals=[dp_mul(dp_mul(unit(i,tau[i]),V),g).get(tau,0) for i,V in enumerate(X)]
            assert vals==[(1 if i==j and i<m else p-1 if i==j else 0) for i in range(2*m)]
        print(f"§11.1 p={p} heights={r}: {2*m} commuting tests, w-centrality, full diagonal pairing passed")

# Extension F_5[T]/(T^8+2). Every root has multiplicative order 32,
# and the order of 5 modulo 32 is 8. Pack polynomial coefficients base 5.
K=5**8
@lru_cache(None)
def digits(a): return tuple(a//5**j%5 for j in range(8))
def pack(L): return sum((v%5)*5**i for i,v in enumerate(L))
@lru_cache(None)
def add(a,b): return pack([x+y for x,y in zip(digits(a),digits(b))])
@lru_cache(None)
def neg(a): return pack([-i for i in digits(a)])
def sub(a,b): return add(a,neg(b))
@lru_cache(None)
def times(a,b):
    if not a or not b: return 0
    if a==1: return b
    if b==1: return a
    if b<a: return times(b,a)
    ans=[0]*8
    for i,x in enumerate(digits(a)):
        for j,y in enumerate(digits(b)):
            k=i+j; ans[k%8]+=x*y*(1 if k<8 else -2)
    return pack(ans)
@lru_cache(None)
def power(a,t):
    if t==0: return 1
    if t==1: return a
    y=power(a,t//2); y=times(y,y)
    return times(a,y) if t%2 else y

def rank(rows):
    lead={}
    for row in rows:
        while any(row):
            i=next(i for i,b in enumerate(row) if b)
            if i not in lead:
                c=power(row[i],K-2)
                assert times(c,row[i])==1
                lead[i]=[times(c,x) for x in row]
                break
            row=[sub(x,times(row[i],y)) for x,y in zip(row,lead[i])]
    return len(lead)

def matmul(A,B):
    C=[]
    for col in B:
        out={}
        for j,b in col.items():
            for i,a in A[j].items():
                out[i]=add(out.get(i,0),times(a,b))
        C.append({i:a for i,a in out.items() if a})
    return C

def fifth(A):
    B=matmul(A,A); return matmul(A,matmul(B,B))

def exceptional_rank():
    rng=Random(398206)
    r=[2,1,2,2,1,2,1,1]
    N=sum(r); m=len(r)//2
    # Variables 0,1 unpaired, 2,3 the first pair, and 4,5 and 6,7 the rest.
    weights=[]; j=1
    for i,height in enumerate(r):
        weights.append((i,1))
        if height==2:
            weights.append((i,5**j)); j+=1
    for trial in range(50):
        e,c,b2,b3=(rng.randrange(5,K) for _ in range(4))
        b=[1,b2,b3]
        D=[neg(power(c,K-2)),1]
        data=[(0,times(D[i],mu)) if i<2 else (times(b[(i-2)//2],mu),0) for i,mu in weights]
        L=[power(add(sub(power(l,5),l),times(e,rho)),5) for l,rho in data]
        if rank([list(digits(l)) for l in L])==N-m: break
    else: raise AssertionError("No rank witness")
    # Multiply the operator Y on the span of w*z_1^a*U^b (0<=a,b<5),
    # w a unit eigenvector of V,D and U=sum b_i u_i. The only products
    # used below are z_1^5=1, U^5=0, V(z_1)=z_1, V(U)=D(z_1)=D(U)=0.
    cols=[]; diffs=[]
    for (l,rho),L0 in zip(data,L):
        er=times(e,rho)
        A=[]
        for j in range(25):
            a,b=divmod(j,5)
            v={j:sub(add(l,a),er),((a+1)%5)*5+b:er}
            if b<4: v[j+1]=neg(rho)
            A.append({i:v for i,v in v.items() if v})
        vals=[]
        for t in range(1,N+1+N-m+1):
            A=fifth(A)
            if t==1:
                for j,col in enumerate(A):
                    ref={j:add(power(l,5),j//5), (j+5)%25:er}
                    assert col=={i:v for i,v in ref.items() if v}
            if t==2:
                for j,col in enumerate(A):
                    ref={j:add(add(power(l,5),j//5),L0),(j+5)%25:er}
                    assert col=={i:v for i,v in ref.items() if v}
            if t>=N+1:
                v=0
                for j,z in A[0].items():
                    if j%5==0: v=add(v,z)
                vals.append(v)
        cols.append(vals)
        diffs.append([sub(y,x) for x,y in zip(vals,vals[1:])])
    assert rank(diffs)==N-m and rank(cols)==N-m+1
    print(f"§11.2 p=5 r={r}; F_(5^8), coefficients (c,e,b2,b3)={c,e,b2,b3}")
    print(f"§11.2 checked Y^5 and Y^25 on all {N} generator blocks, powers j={N+1}..{2*N-m+1}, ranks of differences and powers {rank(diffs)}, {rank(cols)}")

if __name__=='__main__':
    shear()
    nonisotropic_example()
    exceptional_pair_tests()
    exceptional_rank()
