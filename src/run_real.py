"""MovieLens 100K real-data tests. Run: python3 src/run_real.py"""
from pathlib import Path
import numpy as np
from fast_methods import als
from methods import report
ROOT=Path(__file__).resolve().parent.parent

def load_split(path):
    a=np.loadtxt(path,dtype=int,usecols=(0,1,2))
    return a[:,0]-1,a[:,1]-1,a[:,2].astype(float)

def main():
    u,i,r=load_split(ROOT/'data'/'u1.base');ut,it,rt=load_split(ROOT/'data'/'u1.test')
    nu=max(u.max(),ut.max())+1;ni=max(i.max(),it.max())+1
    mu=r.mean(); centered=r-mu
    counts=np.bincount(i,minlength=ni);sums=np.bincount(i,weights=r,minlength=ni)
    means=np.divide(sums,counts,out=np.full(ni,mu),where=counts>0)
    baseline=float(np.sqrt(np.mean((means[it]-rt)**2)))
    print(f'Train {len(r)} test {len(rt)} users {nu} movies {ni} mean {mu:.6f}')
    print(f'Cold users {np.sum(np.bincount(u,minlength=nu)==0)} cold movies {np.sum(counts==0)}')
    print(f'Movie-mean baseline RMSE {baseline:.6f}')
    results=[]
    for k in (2,5,10,20):
        for lam in (.1,1.,10.):
            U,V,J=als(u,i,centered,nu,ni,k,lam,iters=30,seed=0)
            pred=np.clip(mu+np.sum(U[ut]*V[it],axis=1),1,5)
            rmse=float(np.sqrt(np.mean((pred-rt)**2)))
            monotone=bool(np.all(np.diff(J)<=1e-6))
            results.append((k,lam,rmse,monotone))
            print(f'k={k:2d} lambda={lam:4.1f} RMSE={rmse:.6f} monotone={monotone}',flush=True)
    best=min(results,key=lambda x:x[2]);print('BEST',best)
    U,V,_=als(u,i,centered,nu,ni,best[0],best[1],iters=30,seed=0)
    pred=np.clip(mu+np.sum(U[ut]*V[it],axis=1),1,5)
    residual=rt-pred
    print(f'Residual mean {residual.mean():.6f} std {residual.std():.6f}')
    popular=counts[it]>=np.median(counts[counts>0]);
    for label,mask in [('popular',popular),('less_popular',~popular)]:
        print(label,'n',int(mask.sum()),'RMSE',float(np.sqrt(np.mean(residual[mask]**2))))
    np.savetxt(ROOT/'docs'/'real_residuals.csv',np.column_stack([ut+1,it+1,rt,pred,residual]),delimiter=',',header='user,movie,actual,prediction,residual',comments='')
    np.savetxt(ROOT/'docs'/'real_grid.csv',np.array([[a,b,c] for a,b,c,_ in results]),delimiter=',',header='k,lambda,RMSE',comments='')
if __name__=='__main__':main()
