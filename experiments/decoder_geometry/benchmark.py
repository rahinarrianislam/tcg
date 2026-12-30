"""Evaluate matched models and bounded amplitude interventions."""
from .model import *
from .geometry import read,check
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
import hashlib,sys,os

def metrics(y,e,p,w):
    # Group tied prediction scores when computing weighted ranking metrics.
    results=[]
    for j in range(5):
        order=np.argsort(-p[:,j])
        idx=order[e[order,j]]
        a=y[idx,j]
        start=np.r_[0,np.flatnonzero(np.diff(p[idx,j]))+1]
        pos=np.add.reduceat(a*w[idx],start)
        neg=np.add.reduceat((1-a)*w[idx],start)
        tp=pos.cumsum()
        fp=neg.cumsum()
        if tp[-1]*fp[-1]==0:raise ValueError('Missing class')
        auc=(neg*(tp-.5*pos)).sum()/tp[-1]/fp[-1]
        ap=(pos*tp/(tp+fp).clip(1)).sum()/tp[-1]
        results.append([auc,ap])
    return np.mean(results,0)

def compare(y,e,pid,p,out,n):
    # Verify custom weighted metrics against standard metric implementations.
    _,ix=np.unique(pid,return_inverse=True)
    b=[]
    for v in p:
        truth=np.mean([[fn(y[m,j],v[m,j]) for fn in (roc_auc_score,average_precision_score)] for j,m in enumerate(e.T)],axis=0)
        np.testing.assert_allclose(metrics(y,e,v,np.ones(len(y))),truth,atol=1e-10)
        b.append(truth)
    print('AC10 control, AC8, AC9 macro AUROC and AP',b,flush=True)
    rng=np.random.default_rng(51)
    m=ix.max()+1
    draws=[]
    for k in range(n):
        w=np.bincount(rng.integers(m,size=m),minlength=m)[ix]
        draws.append([metrics(y,e,v,w) for v in p])
        if (k+1)%1000==0:print('Bootstrap',k+1,flush=True)
    draws=np.array(draws)
    rows=[]
    for i,j in [(1,0),(2,0),(2,1)]:
        for h,name in enumerate(['macro_AUROC','macro_AP']):
            lo,hi=np.quantile(draws[:,i,h]-draws[:,j,h],[.025/6,1-.025/6])
            rows.append([['control','AC8','AC9'][i],['control','AC8','AC9'][j],name,b[i][h]-b[j][h],lo,hi])
    table=pd.DataFrame(rows,columns=['candidate','reference','metric','delta','adj_low','adj_high'])
    table.to_csv(out/'paired.csv',index=False)
    print(table.to_string(index=False))

def probe(a,models,encode,out):
    # Investigate prediction sensitivity to individual waveform-group interventions.
    def preds(u):
        x,b=encode(u,True)
        return np.array([expit(run(P,x,b)[0]) for P in models])
    p=preds(a)
    rows=[]
    for g,name in enumerate(['P','QRS','T']):
        best=np.full(p.shape[1:],np.inf)
        chosen=np.zeros_like(best)
        agree=np.zeros_like(best)
        tested=np.zeros(len(a),bool)
        for step in [.025,.05,.1,.15,.2]:
            for sign in [-1,1]:
                factor=1+sign*step
                v=change(a,g,factor)
                group=slice(3*g,3*g+3)
                bounds=np.array([[3,3,0,0,0,0],[3,3,10,10,5,5],[6,6,0,0,0,0]])[g]
                allow=(abs(v[:,group,:18:3])<=bounds+1e-8).all((1,2))
                tested|=allow
                q=preds(v)
                flip=(p.mean(0)>=.5)!=(q.mean(0)>=.5)
                rms=1000*np.sqrt(np.mean((v[:,group,18:]-a[:,group,18:])**2,axis=(1,2)))
                hit=allow[:,None]&flip&(rms[:,None]<best)
                best[hit]=np.broadcast_to(rms[:,None],hit.shape)[hit]
                chosen[hit]=factor
                agree[hit]=(((p>=.5)!=(q>=.5))&((p>=.5)==(p.mean(0)>=.5))).mean(0)[hit]
        np.savez(out/f"edits_{name}.npz",factor=chosen,rms=best,agreement=agree,baseline=p.mean(0))
        for j,c in enumerate(['CD','HYP','MI','NORM','STTC']):
            h=np.isfinite(best[:,j])
            rows.append([name,c,tested.sum(),h.sum(),np.median(best[h,j]) if h.any() else np.nan, (agree[h,j]>=.8).sum()])
    table=pd.DataFrame(rows,columns=['group','class','tested','flips','median_grid_rms_uV','stable_flips'])
    table.to_csv(out/'probes.csv',index=False)
    print(table.to_string(index=False))

def main():
    # Load the established cohort and verify diagnostic class ordering.
    from experiments.commercial_benchmarks.train_multilabel_tcg import load_cohort,load_targets,CLASSES
    from preprocessing.fit import model_12cdf
    cohort,f=load_cohort()
    y,e=load_targets(cohort,f)
    assert list(CLASSES)==['CD','HYP','MI','NORM','STTC']
    ids=cohort.ecg_id.to_numpy()
    pid=cohort.patient_id.to_numpy()
    digest=hashlib.sha256()
    for path in [Path(__file__),Path(__file__).with_name('geometry.py'),Path(__file__).with_name('model.py')]:
        digest.update(path.read_bytes())
    for item in (ids,pid,f,y,e):digest.update(item.tobytes())
    rows=[];features=[]
    sample=set(np.random.default_rng(42).choice(np.flatnonzero(f<=7),50,replace=False))
    for i,k in enumerate(ids):
        raw=Path(f'tcg_tensor_{k}.npz').read_bytes()
        digest.update(raw)
        import io
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            assert z['ecg_id'].item()==k
            x=read(z)
            if i in sample:rows.extend(check(z,model_12cdf))
            features.append(tokens(x))
        if (i+1)%1000==0:print('Prepared',i+1,flush=True)
    a=np.array(features)
    assert np.isfinite(a).all()
    from experiments.output_directory import output_directory
    out = output_directory('decoder_geometry', digest.hexdigest()[:20])
    out.mkdir(exist_ok=True,parents=True)
    print('Output',out)
    tab=pd.DataFrame(rows,columns=['jac_error','condition','rank'])
    tab.to_csv(out/'X34.csv',index=False)
    print(tab.describe())
    val=f==9
    encode=prepare(a,f<=7)
    results=[]
    for kind,name in enumerate(['control','AC8','AC9']):
        models=[]
        for seed in range(42,47):
            path=out/f'{name}_{seed}.npz'
            if not path.exists():
                P,epoch,loss=train(a,y,e,f,kind,seed,encode)
                tmp=path.with_suffix('.tmp.npz')
                np.savez(tmp,*P,epoch=epoch,loss=loss)
                os.replace(tmp,path)
            with np.load(path) as z:
                models.append([z[f'arr_{j}'] for j in range(8)])
                print(name,seed,z['epoch'],z['loss'],flush=True)
        x,b=encode(a[val],kind!=0)
        results.append(np.mean([expit(run(P,x,b)[0]) for P in models],0))
    np.savez(out/'validation.npz',predictions=results,ecg_id=ids[val],patient_id=pid[val],y=y[val],eligible=e[val],classes=CLASSES)
    print('X5/X6',flush=True)
    probe(a[val],models,encode,out)
    compare(y[val],e[val],pid[val],results,out,10000)
    (out/'DONE.txt').write_text('15 fits completed')
    print('DONE',out)
if __name__=='__main__':main()
