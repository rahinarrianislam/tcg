"""Compare predictions within identical accompanying diagnoses."""
import numpy as np
from sklearn.metrics import roc_auc_score
a=np.load('results/multilabel_tcg_v1/fde6526b2f1c287abd14/ensemble_predictions.npz',allow_pickle=False)
y=a['actual']; e=a['eligible'];pid=a['patient_id'];s=[a[k] for k in ['baseline_probabilities','probabilities']]
assert np.unique(a['ecg_id']).size==len(y)
assert list(a['classes'])==['CD','HYP','MI','NORM','STTC'] and len(y)==2146
for c in [0,1,2,4]:
 valid=e.all(1)&(y[:,3]==0)&(y[:,[0,1,2,4]].sum(1)>y[:,c])
 keys=(y*2**np.arange(5)).sum(1)-y[:,c]*2**c
 print(a['classes'][c], 'overall', [roc_auc_score(y[e[:,c],c],p[e[:,c],c]) for p in s])
 A=[];B=[]
 for k in np.unique(keys[valid]):
  g=valid&(keys==k);i,j=[np.where(g&(y[:,c]==label))[0] for label in (1,0)]
  if not len(i)*len(j):continue
  l,r=np.where(pid[i,None]!=pid[j]);A.extend(i[l]);B.extend(j[r])
  print(a['classes'][np.where(y[i[0]] & (np.arange(5)!=c))[0]],len(i),len(j),[round(float(.5+.5*np.sign(p[i[l],c]-p[j[r],c]).mean()),4) for p in s])
 A=np.asarray(A);B=np.asarray(B)
 pats,ix=np.unique(pid[np.r_[A,B]],return_inverse=True);left,right=ix.reshape(2,-1)
 vals=np.array([np.sign(p[A,c]-p[B,c])*.5+.5 for p in s])
 print('unique',len(np.unique(A)),len(np.unique(B)),len(pats),len(A),vals.mean(1))
 from scipy.sparse import csr_matrix
 m=len(pats)
 mats=[csr_matrix((v,(left,right)),shape=(m,m)) for v in [np.ones(len(A)),*vals]]
 rng=np.random.default_rng(42);out=[]
 for _ in range(100):
  w=rng.multinomial(m,np.full(m,1/m),size=100).T.astype(float)
  n,x,z=[(w*(mat@w)).sum(0) for mat in mats]
  out.extend((z-x)/n)
 print('diff',np.mean(vals[1]-vals[0]),np.quantile(out,[.00625,.025,.975,.99375]))
