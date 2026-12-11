"""ALS from scratch. Core uses NumPy arrays, arithmetic and matrix products only."""
import numpy as np

def my_gauss_solve(A,b):
    """Solve Ax=b by Gaussian elimination with partial pivoting."""
    a=np.array(A,dtype=float,copy=True); y=np.array(b,dtype=float,copy=True); n=len(y)
    for j in range(n):
        p=j+int(np.argmax(np.abs(a[j:,j])))
        if abs(a[p,j])<1e-13: raise ValueError('Singular system')
        a[[j,p]]=a[[p,j]]; y[[j,p]]=y[[p,j]]
        for i in range(j+1,n):
            f=a[i,j]/a[j,j]; a[i,j:]-=f*a[j,j:]; y[i]-=f*y[j]
    x=np.zeros(n)
    for i in range(n-1,-1,-1):x[i]=(y[i]-a[i,i+1:]@x[i+1:])/a[i,i]
    return x

def my_center(R,mask):
    """mu = sum_(u,i)inOmega r_ui / |Omega|; X_ui = r_ui-mu on Omega."""
    mu=float(np.mean(R[mask])); return np.where(mask,R-mu,0.0),mu

def my_initialize(nu,ni,k,seed=0):
    """Initialize U and V with small random entries."""
    rng=np.random.default_rng(seed)
    return rng.normal(0,.1,(nu,k)),rng.normal(0,.1,(ni,k))

def my_update(R,mask,fixed,lam,axis='user'):
    """Solve (V_u^T V_u + lambda I)u_u = V_u^T r_u (or the movie analogue)."""
    if axis=='movie':R=R.T;mask=mask.T
    k=fixed.shape[1]; out=np.zeros((R.shape[0],k)); eye=np.eye(k)
    for j in range(R.shape[0]):
        idx=mask[j]; X=fixed[idx]
        if len(X):out[j]=my_gauss_solve(X.T@X+lam*eye,X.T@R[j,idx])
    return out

def my_objective(R,mask,U,V,lam):
    """J = sum_Omega (r_ui - u_u^T v_i)^2 + lambda (||U||_F^2+||V||_F^2)."""
    err=(R-U@V.T)[mask]
    return float(err@err+lam*(np.sum(U*U)+np.sum(V*V)))

def my_als(R,mask,k=3,lam=1.,iters=50,seed=0,center=False):
    """Alternate exact minimizers; return U,V and objective after each full sweep."""
    R=np.asarray(R,float);mask=np.asarray(mask,bool)
    X,mu=my_center(R,mask) if center else (np.where(mask,R,0.),0.)
    U,V=my_initialize(*R.shape,k,seed)
    hist=[my_objective(X,mask,U,V,lam)]
    for _ in range(iters):
        U=my_update(X,mask,V,lam,'user')
        V=my_update(X,mask,U,lam,'movie')
        hist.append(my_objective(X,mask,U,V,lam))
    return U,V,np.asarray(hist)

def my_predict(U,V,mu=0.,clip=False):
    """rhat_ui = mu + u_u^T v_i; clip only for final ratings if requested."""
    P=mu+U@V.T
    return np.clip(P,1,5) if clip else P

def my_rmse(pred,true,mask):
    return float(np.sqrt(np.mean((pred[mask]-true[mask])**2)))

def report(name,mine,ref):
    a=np.asarray(mine,float);b=np.asarray(ref,float)
    print(f'{name:32s} max|diff|={np.max(np.abs(a-b)):.3e} rel={np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-15):.3e}')
