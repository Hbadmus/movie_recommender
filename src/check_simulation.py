import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from methods import *
from simulate import simulate_ratings
from pathlib import Path
OUT=Path(__file__).resolve().parent.parent/'docs';OUT.mkdir(exist_ok=True)
R,T,M=simulate_ratings()
U,V,J=my_als(R,M,k=3,lam=1,iters=50,seed=0)
print('J initial/final',J[0],J[-1]);print('monotonic',bool(np.all(np.diff(J)<=1e-9)))
print('hidden ALS RMSE',my_rmse(U@V.T,T,~M))
fill=np.where(M,R,R[M].mean());a,s,vt=np.linalg.svd(fill,full_matrices=False)
print('hidden mean-filled SVD RMSE',my_rmse((a[:,:3]*s[:3])@vt[:3],T,~M))
x=V[M[0]];b=x.T@R[0,M[0]];A=x.T@x+np.eye(3)
report('user update vs numpy.solve',my_gauss_solve(A,b),np.linalg.solve(A,b))
fig,ax=plt.subplots();ax.plot(range(len(J)),J);ax.set(xlabel='ALS full sweeps',ylabel='Objective J',title='ALS objective convergence');fig.tight_layout();fig.savefig(OUT/'objective.png',dpi=160);plt.close(fig)
fractions=[.05,.1,.3,.5,.7];errors=[]
for f in fractions:
 rr,tt,mm=simulate_ratings(frac=f)
 uu,vv,jj=my_als(rr,mm,k=3,lam=1,iters=50)
 e=my_rmse(uu@vv.T,tt,~mm);errors.append(e)
 print(f'frac={f:.2f}, observed={mm.sum()}, hidden RMSE={e:.5f}, monotone={np.all(np.diff(jj)<=1e-9)}')
fig,ax=plt.subplots();ax.loglog(fractions,errors,'o-');ax.set(xlabel='Observed fraction',ylabel='Hidden-entry RMSE',title='Sparse-data stress test');fig.tight_layout();fig.savefig(OUT/'stress.png',dpi=160);plt.close(fig)
# sample-size check with constant 30% density
sizes=[(30,24),(60,48),(100,80),(150,120)];errs=[]
for nu,ni in sizes:
 rr,tt,mm=simulate_ratings(nu=nu,ni=ni)
 uu,vv,_=my_als(rr,mm,k=3,lam=1,iters=50)
 errs.append(my_rmse(uu@vv.T,tt,~mm))
 print('size',nu,ni,'RMSE',errs[-1])
fig,ax=plt.subplots();ax.loglog([a*b for a,b in sizes],errs,'o-');ax.set(xlabel='Number of matrix entries',ylabel='Hidden-entry RMSE',title='Recovery versus sample size');fig.tight_layout();fig.savefig(OUT/'sample_sizes.png',dpi=160);plt.close(fig)
