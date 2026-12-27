"""Small rank certificates for all height-one exceptional congruences in p=5.
The field is F_5[r]/(r^4-2), where r has order 16 and ord_16(5)=4.
The pair model uses the basis (1+u)^c(1+z)^d for 0<=c,d<=4.
No matrices of dimension 5^8 are formed.
"""
import numpy as np

f = np.arange(625,dtype=int)
digits = (f[:,None]//np.array([1,5,25,125]))%5
add = (digits[:,None,:]+digits[None,:,:])%5 @ np.array([1,5,25,125])
neg = (-digits)%5 @ np.array([1,5,25,125])
mul = np.zeros((625,625),dtype=np.int32)
for j in range(4):
    term = np.zeros_like(mul)
    for a in range(4):
        b=(j-a)%4
        term += (1 if a+b<4 else 2) * np.outer(digits[:,a],digits[:,b])
    mul += (term%5)*(5**j)
assert np.all(np.count_nonzero(mul[1:],axis=1)==624)
inv = np.argmax(mul == 1,axis=1)


def mm(a,b):
    q = np.zeros((a.shape[0],b.shape[1]),dtype=int)
    for k in range(a.shape[1]):
        q = add[q, mul[a[:,k,None], b[None,k,:]]]
    return q


def fifth(a):
    if np.ndim(a) < 2:
        t = mul[a,a]
        return mul[mul[t,t],a]
    b = mm(a,a)
    return mm(mm(b,b),a)


def rank(rows):
    y = np.array(rows,dtype=int)
    n,m = y.shape
    i=0
    for j in range(m):
        ix = np.flatnonzero(y[i:,j])
        if not ix.size:continue
        q = i+ix[0]
        y[[q,i]] = y[[i,q]]
        y[i,:] = mul[y[i,:],inv[y[i,j]]]
        for l in range(i+1,n):
            y[l,:] = add[y[l,:],neg[mul[y[l,j],y[i,:]]]]
        i += 1
    return i


def contact(a,lam,second):
    # D_i=a_i((1+u_i)d/du_i-(1+z_i)d/dz_i).
    # First case: G=1+sum_i a_i(1-(1+z_i)).
    # Second case: G=sum_i a_i((1+u_i)(1+z_i)-(1+z_i)).
    # On (1+lam*t) times the pair algebra, Q acts as D+lam*G.
    # Different pairs commute. Their p^j powers add.
    p0 = 0 if second else lam
    matrices=[]
    for ai in a:
        y = np.zeros((25,25),dtype=int)
        for c,d in np.ndindex(5,5):
            col=5*c+d
            y[col,col] = mul[ai,(c-d)%5]
            j=5*((c+1)%5)+(d+1)%5 if second else col
            k=5*c+(d+1)%5
            y[j,col] = add[y[j,col],mul[lam,ai]]
            y[k,col] = add[y[k,col],neg[mul[lam,ai]]]
        matrices.append(y)
    rows=[]
    start=2*len(a)+1+int(second)
    for j in range(1,start+len(a)+1):
        matrices=[fifth(y) for y in matrices]
        a=fifth(a)
        p0=fifth(p0)
        if j<start: continue
        val=p0
        for y in matrices:
            for entry in y[:,0]:
                val=add[val,entry]
        rows.append(list(a)+[mul[val,inv[lam]]])
    return rank(rows), rows


def witt():
    r,s,t = 5,25,125
    # D_0, evaluated on x0,x1,z1,x2,z2,x3,z3.
    row = np.array([r,add[1,r],neg[r],s,add[1,neg[s]],t,add[1,neg[t]]])
    obs=[]
    for j in range(1,11):
        row = fifth(row)
        if j>=7:obs.append(row)
    assert rank(obs)==4
    # X acts on k[y], y^5=1 as y^2/(1+y) d/dy. Compute on y^j.
    y=np.roll(np.eye(5,dtype=int),1,axis=0)
    fac=add[y,np.eye(5,dtype=int)]
    mult=np.eye(5,dtype=int)
    for _ in range(4):mult=mm(fac,mult)
    mult=mul[mult,inv[2]]
    assert np.array_equal(mm(fac,mult),np.eye(5,dtype=int))
    diff=np.diag(np.arange(1,5,dtype=int),1)
    x=mm(mm(mm(y,y),mult),diff)
    val=fifth(fifth(x))[:,1]
    assert np.any(val)
    print('W(7;1) rank(D^5^j, j=7..10) =',rank(obs),', X^25(y) in the y-powers basis =',list(map(int,val)))


if __name__=='__main__':
    witt()
    for second in (False,True):
        a=np.array([5,25,125] if second else [5,25])
        for lam in range(1,625):
            dim, rows = contact(a,lam,second)
            if dim==len(a)+1:
                print(f'K({2*len(a)+1};1), lambda={lam}, rank={dim}, rows={[list(map(int,row)) for row in rows]}')
                break
        else:
            raise ValueError('no rank witness')
