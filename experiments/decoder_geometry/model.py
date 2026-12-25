"""Train matched attention models on nine lead and waveform tokens."""
import numpy as np
from scipy.special import expit,softmax
from .geometry import basis,T

def tokens(x):
    # Keep one actual beat nearest the recording median in decoded voltage.
    u=basis(x,T[::6])*x[...,0,None]
    v=u.sum(-2)
    i=np.mean((v-np.median(v,axis=0))**2,axis=(1,2)).argmin()
    blocks=[]
    for l,r in [(0,2),(2,8),(8,10)]:
        a=x[i,:,l:r].reshape(3,-1)
        blocks.append(np.c_[np.pad(a,((0,0),(0,18-a.shape[1]))),u[i,:,l:r].sum(1)])
    return np.concatenate(blocks)

def change(x,g,f):
    # Scale paired weights together. The decoder is linear in these weights.
    a=x.copy()
    a[:,3*g:3*g+3,0:18:3]*=f
    a[:,3*g:3*g+3,18:]*=f
    return a

def init(d,rng,h=24):
    def w(i,j):return rng.normal(size=(i,j))/np.sqrt(i)
    return [w(d,h),w(h,h),w(h,h),w(h,h),w(h,2*h),w(2*h,h),w(9*h,5),np.zeros(5)]

def run(P,x,bias):
    # One self-attention block with residual paths and a pointwise feedforward layer.
    W,Q,K,V,F,G,H,b=P
    t=np.tanh(x@W)
    q,k,v=t@Q,t@K,t@V
    s=q.shape[-1]**-.5
    tr=lambda a:a.swapaxes(-1,-2)
    A=softmax(s*(q@tr(k))-bias,axis=-1)
    u=t+A@v
    z=np.tanh(u@F)
    r=(u+z@G).reshape(len(x),-1)
    def backward(d):
        def dot(a,c):return a.reshape(-1,a.shape[-1]).T@c.reshape(-1,c.shape[-1])
        dr=(d@H.T).reshape(t.shape)
        dz=(dr@G.T)*(1-z*z)
        du=dr+dz@F.T
        dv=tr(A)@du
        da=du@tr(v)
        dl=s*A*(da-(A*da).sum(-1,keepdims=True))
        dq,dk=dl@k,tr(dl)@q
        dt=du+dq@Q.T+dk@K.T+dv@V.T
        return [dot(x,dt*(1-t*t)),dot(t,dq),dot(t,dk),dot(t,dv),dot(u,dz),dot(z,dr),r.T@d,d.sum(0)]
    return r@H+b,backward

def prepare(a,train):
    mu=a[train].mean(0)
    sd=a[train].std(0).clip(.001)
    def dist(u):
        v=u[:,:,18:]
        j=(v*v).mean(-1)
        return np.maximum(0,j[:,:,None]+j[:,None,:]-2*v@v.swapaxes(1,2)/v.shape[-1])
    l,r=np.triu_indices(9,1)
    scale=max(1e-8,np.median(dist(a[train])[:,l,r]))
    def encode(u,geo):
        x=np.clip((u-mu)/sd,-6,6)
        pos=np.broadcast_to(np.eye(9),(len(u),9,9))
        return np.concatenate([x,pos],2),np.log1p(dist(u)/scale) if geo else 0.
    return encode

def train(a,y,e,f,kind,seed,encode,epochs=35):
    rng=np.random.default_rng(seed)
    aug=np.random.default_rng(seed+111)
    P=init(a.shape[-1]+9,rng)
    m=[np.zeros_like(w) for w in P]
    v=[w.copy() for w in m]
    best=np.inf
    it=0
    stop=f==8
    xe,be=encode(a[stop],kind!=0)
    for epoch in range(epochs):
        ids=rng.permutation(np.flatnonzero(f<=7))
        for start in range(0,len(ids),128):
            i=ids[start:start+128]
            t,back=run(P,*encode(a[i],kind!=0))
            d=(expit(t)-y[i])*e[i]/max(1,e[i].sum())
            if kind==2:
                # Penalize logit drift under small, local amplitude changes.
                alt=change(a[i],aug.integers(3),aug.choice([.98,1.02]))
                h,back2=run(P,*encode(alt,True))
                delta=.5*(t-h)/t.size
                grads=[g+j for g,j in zip(back(d+delta),back2(-delta))]
            else:grads=back(d)
            it+=1
            for w,g,l,r in zip(P,grads,m,v):
                l*=.9;l+=.1*g
                r*=.999;r+=.001*g*g
                w-=.001*((l/(1-.9**it))/(np.sqrt(r/(1-.999**it))+1e-8)+.001*w)
        t=run(P,xe,be)[0]
        loss=(np.logaddexp(0,t)-t*y[stop])[e[stop]].mean()
        if not np.isfinite(loss):raise ValueError('Nonfinite loss')
        if loss<best:
            saved=[w.copy() for w in P];best=loss;ep=epoch
        if epoch-ep>=5:break
    return saved,ep+1,best
