"""Finite checks for two-variable Hamiltonian examples and the graded symbol argument.
All arithmetic for the Lie brackets and row reductions is in prime fields.
This script is supplemental. The proofs in the manuscript do not depend on it.
"""
from collections import defaultdict
from itertools import product, combinations
from math import comb


def hamiltonian_complex(p, a, b):
    # F=dx^dy, theta=x^(q-1)dx. Index i*r+j means x^(i)y^(j).
    q, r = p**a, p**b
    n=q*r
    def product_coefficient(i,j,k,l):
        if i+k>=q or j+l>=r:
            return 0
        return (comb(i+k,i)*comb(j+l,j))%p
    def bracket(u,v):
        i,j=divmod(u,r)
        k,l=divmod(v,r)
        s=0
        if j>0:
            s+=(-1 if k==0 else 1)*product_coefficient(i,j-1,(k-1)%q,l)
        if l>0:
            s-=(-1 if i==0 else 1)*product_coefficient((i-1)%q,j,k,l-1)
        s%=p
        if s==0:
            return 0,0
        assert 0<=j+l-1<r
        return ((i+k-1)%q)*r+(j+l-1),s
    B=[[bracket(i,j) for j in range(n)] for i in range(n)]
    assert all(B[i][j][0]==B[j][i][0] and not (B[i][j][1]+B[j][i][1])%p
               for i in range(n) for j in range(n))
    # The image of d_1 has rank n iff every basis member is a bracket.
    rank1=len({v for row in B for v,s in row if s!=0})
    pivots={}
    num_tests=0
    for i,j,k in combinations(range(n),3):
        row={}
        jacobi=defaultdict(int)
        for a0,b0,c0 in ((i,j,k),(j,k,i),(k,i,j)):
            v,s=B[a0][b0]
            if not s:
                continue
            w,z=B[v][c0]
            jacobi[w]+=s*z
            if v==c0:
                continue
            if v>c0:
                v,c0,s=c0,v,-s
            cn=v*n+c0
            t=(row.get(cn,0)+s)%p
            if t:
                row[cn]=t
            else:
                row.pop(cn,None)
        assert all(z%p==0 for z in jacobi.values())
        num_tests+=1
        while row:
            h=min(row)
            if h not in pivots:
                inv=pow(row[h],-1,p)
                pivots[h]={u:t*inv%p for u,t in row.items()}
                break
            coeff=row[h]
            for u,t in pivots[h].items():
                v=(row.get(u,0)-coeff*t)%p
                if v:
                    row[u]=v
                else:
                    row.pop(u,None)
    assert rank1==n
    rank2=len(pivots)
    dim2=comb(n,2)-rank2-rank1
    assert dim2==0
    print(f'p={p} heights=({a},{b}) dim={n} triples={num_tests} dim C2={comb(n,2)} d1 rank={rank1} d2 rank={rank2} dim H2={dim2}',flush=True)


def graded_check(p, heights, twisted):
    # All possible nonzero image components in the minimal-degree argument.
    n=len(heights)
    tau=tuple(p**r-1 for r in heights)
    total=0
    alternatives=defaultdict(int)
    for k,l in combinations(range(n),2):
        for s,t in combinations(range(n),2):
            for c in ([1] if twisted else range(p)):
                req=[(int(i in (k,l))+int(i in (s,t))+c)%p for i in range(n)]
                for alpha in product(*(range(req[i],tau[i]+1,p) for i in range(n))):
                    if alpha[k]+alpha[l]==0 or sum(alpha)<3:
                        continue
                    total+=1
                    if twisted:
                        assert alpha[l]<tau[l] and sum(alpha)>=4 and comb(alpha[k],2)%p
                        alternatives['twisted']+=1
                        continue
                    assert sum(alpha)>=4
                    selected=False
                    for i in range(n):
                        if alpha[i]<2:
                            continue
                        for v in (k,l):
                            if i==v or alpha[v]>=tau[v]:
                                continue
                            h=alpha[i] if sum(alpha)-alpha[i]>=2 else 2
                            if comb(alpha[i],h)%p and sum(alpha)-h>=2:
                                selected=True
                                break
                        if selected:
                            break
                    if selected:
                        alternatives['bracket']+=1
                        continue
                    supported=False
                    for mask in range(1<<n):
                        if (mask>>k&1)==(mask>>l&1):
                            continue
                        if not 2<=mask.bit_count()<=n-2:
                            continue
                        d=sum(u for i,u in enumerate(alpha) if mask>>i&1)
                        if 2<=d<=sum(alpha)-2:
                            supported=True
                            break
                    if supported:
                        alternatives['partition']+=1
                        continue
                    i=max(range(n),key=alpha.__getitem__)
                    assert alpha[i]>=2 and sum(alpha)-alpha[i]<=1
                    v,l0=(l,k) if alpha[k]>=alpha[l] else (k,l)
                    beta=list(alpha)
                    if alpha[v]>0:
                        assert alpha[v]==1 and alpha[l0]==alpha[i]
                        beta[v]-=1
                    else:
                        beta[l0]-=1
                    assert beta[v]==0 and sum(beta)>=3 and sum(t>0 for t in beta)<=2
                    assert any(w!=v and beta[w]==0 for w in range(n))
                    assert len({(beta[r]-int(v==r)-int(r in (s,t)))%p for r in range(n)})==1
                    assert any(beta[r]%p for r in range(n))
                    assert any(2<=h<=sum(beta)-1 and comb(e,h)%p for e in beta for h in range(2,e+1))
                    alternatives['split']+=1
    print('p=',p, 'heights=', heights, 'twisted=',twisted,'nontrivial tests=',total,dict(alternatives),flush=True)


if __name__=='__main__':
    for p,a,b in ((5,1,1),(7,1,1),(5,1,2),(5,2,1)):
        hamiltonian_complex(p,a,b)
    for p in (5,7):
        for heights in ((1,1,1),(1,2,2),(2,1,1,1),(1,1,1,1,1),(2,1,2,1,1,1)):
            graded_check(p,heights,True)
            if len(heights)>=4:
                graded_check(p,heights,False)

def truncated_symbol_check(p,heights):
    # The coefficient rows of (P(s+t)-P(s)-P(t)) pi(s,t).
    n=len(heights)
    assert n%2==0
    q=[p**a for a in heights]
    rows=defaultdict(dict)
    odd=0
    for a in product(*(range(t) for t in q)):
        if sum(a)%2==0:
            continue
        odd+=1
        for h in product(*(range(t+1) for t in a)):
            if h==a or sum(h)==0:
                continue
            b=1
            for r,w in zip(a,h):
                b=b*comb(r,w)%p
            if b==0:
                continue
            v=[r-w for r,w in zip(a,h)]
            for i in range(n):
                j=i^1
                if h[i]+1>=q[i] or v[j]+1>=q[j]:
                    continue
                m=list(h)+v
                m[i]+=1
                m[n+j]+=1
                row=rows[tuple(m)]
                row[a]=(row.get(a,0)+(-1 if i%2 else 1)*b)%p
    pivots={}
    for row in rows.values():
        row={a:c for a,c in row.items() if c}
        while row:
            a=min(row)
            if a not in pivots:
                inv=pow(row[a],-1,p)
                pivots[a]={u:t*inv%p for u,t in row.items()}
                break
            coeff=row[a]
            for u,t in pivots[a].items():
                v=(row.get(u,0)-coeff*t)%p
                if v:
                    row[u]=v
                else:
                    row.pop(u,None)
    assert odd-len(pivots)==sum(heights)
    print(f'odd symbols p={p} heights={heights} columns={odd} rank={len(pivots)} kernel={odd-len(pivots)}',flush=True)


if __name__=='__main__':
    for p,heights in ((5,(1,1)),(5,(2,1)),(5,(1,2)),(5,(2,2)),(5,(1,1,1,1)),(7,(1,1,1,1))):
        truncated_symbol_check(p,heights)
