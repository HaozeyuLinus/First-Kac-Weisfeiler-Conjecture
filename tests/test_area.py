"""Check the elementary area correction in two divided power variables."""
import math
from random import Random

p = 5
one = {(0,0):1}

def plus(f,g,scalar=1):
    out = f.copy()
    for a,c in g.items():
        val = (out.get(a,0)+scalar*c)%p
        if val:
            out[a] = val
        else:
            out.pop(a,None)
    return out

def times(f,g):
    out={}
    for (i,j),a in f.items():
        for (k,l),b in g.items():
            if i+k >= qx or j+l >= qz:
                continue
            val=(out.get((i+k,j+l),0)+a*b*math.comb(i+k,i)*math.comb(j+l,j))%p
            if val:
                out[i+k,j+l]=val
            else:
                out.pop((i+k,j+l),None)
    return out

def diff(f,index):
    return {(i-int(index==0),j-int(index==1)):c for (i,j),c in f.items() if (i,j)[index]}

def sub(f,h,index):
    g=f.copy()
    w=one
    for j in range(1,p):
        w=times(w,h)
        if not w: break
        f=diff(f,index)
        g=plus(g,times(w,f),pow(math.factorial(j),-1,p))
    return g

def check(qx,qz):
    rng=Random(777*qx+qz)
    t={(i,j):rng.randrange(p) for i in range(qx) for j in range(qz) if (i,j)!=(qx-1,qz-1)}
    t[0,0]=1
    t={m:c for m,c in t.items() if c}
    f=one
    total=0
    for d in range(1,qx+qz-2):
        residual=plus(t,f,-1)
        for (a,b),c in residual.items():
            if a+b!=d: continue
            index=0 if (b and a+1<qx) else 1
            h={(a+int(index==0),b+int(index==1)):c}
            i,j=next(iter(h))
            assert 0<i<qx and 0<j<qz
            assert times(h,{(qx-1,qz-1):1})=={}
            for v in [(1,0),(0,1),(qx-1,qz-1)]+([(5,0)] if qx>5 else [])+([(0,5)] if qz>5 else []):
                z={v:1}
                for l in range(2):
                    assert diff(sub(z,h,index),l)==plus(sub(diff(z,l),h,index),times(diff(h,l),sub(diff(z,index),h,index)))
            f=times(sub(f,h,index),plus(one,diff(h,index)))
            assert (qx-1,qz-1) not in f
            total+=1
        assert all(a+b>d for a,b in plus(t,f,-1))
    assert f==t
    print('ok',p,qx,qz,total)
for qx,qz in [(5,5),(5,25),(25,5),(25,25)]:
    check(qx,qz)
