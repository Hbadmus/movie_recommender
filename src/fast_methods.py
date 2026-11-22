import numpy as np

def batched_solve(A,b):
    A=A.copy(); b=b.copy(); n,k=b.shape; rows=np.arange(n)
    for j in range(k):
        p=j+np.argmax(np.abs(A[:,j:,j]),axis=1)
        tmp=A[rows,j,:].copy(); A[rows,j,:]=A[rows,p,:]; A[rows,p,:]=tmp
        tmp=b[rows,j].copy();b[rows,j]=b[rows,p];b[rows,p]=tmp
        for i in range(j+1,k):
            f=A[:,i,j]/A[:,j,j]
            A[:,i,j:]-=f[:,None]*A[:,j,j:]
            b[:,i]-=f*b[:,j]
    x=np.zeros_like(b)
    for j in range(k-1,-1,-1):
        x[:,j]=(b[:,j]-np.sum(A[:,j,j+1:]*x[:,j+1:],axis=1))/A[:,j,j]
    return x

def update(ids,other_ids,ratings,fixed,n,k,lam):
    A=np.zeros((n,k,k));b=np.zeros((n,k));
    v=fixed[other_ids]
    np.add.at(b,ids,v*ratings[:,None])
    for j in range(k):
        for t in range(j,k):
            vals=v[:,j]*v[:,t]
            np.add.at(A[:,j,t],ids,vals)
            if t!=j:A[:,t,j]=A[:,j,t]
    A[:,np.arange(k),np.arange(k)]+=lam
    return batched_solve(A,b)

def als(u,i,r,nu,ni,k,lam,iters=30,seed=0):
    rng=np.random.default_rng(seed);U=rng.normal(0,.1,(nu,k));V=rng.normal(0,.1,(ni,k));
    hist=[]
    for _ in range(iters):
        U=update(u,i,r,V,nu,k,lam)
        V=update(i,u,r,U,ni,k,lam)
        pred=np.sum(U[u]*V[i],axis=1)
        hist.append(float(np.sum((r-pred)**2)+lam*(np.sum(U*U)+np.sum(V*V))))
    return U,V,np.array(hist)
