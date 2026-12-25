"""Verify the ten-CDF decoder and measure local parameter sensitivity."""
import numpy as np
from scipy.special import ndtr

T = np.arange(-90,198)*1000/360
S = np.array([1,-1,-1,1,1,-1,-1,1,1,-1])
scale = np.r_[np.tile([.1,10.,10.],10),.1]

def basis(x,t=T):
    w,m,s = np.moveaxis(x,-1,0)
    z = (t-m[...,None])/s[...,None]
    u = np.ones(10)
    u[8:] = -1
    return ndtr(z*u[:,None])*S[:,None]

def decode(p):
    x=p[..., :30].reshape(*p.shape[:-1],10,3)
    return (basis(x)*x[...,0,None]).sum(-2)+p[...,30,None]

def verify(p):
    x=p[:30].reshape(10,3)
    w,m,s=x.T
    z=(T-m[:,None])/s[:,None]
    sign=S.copy()
    sign[8:]*=-1
    dm=-(w*sign/s)[:,None]*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    J=np.column_stack([np.stack([basis(x),dm,dm*z],axis=1).reshape(30,-1).T,np.ones(288)])
    step=scale*1e-5
    fd=((decode(p+np.diag(step))-decode(p-np.diag(step)))/(2*step[:,None])).T
    err=np.max(abs(fd-J)*scale)
    if err>1e-7: raise ValueError(err)
    sv=np.linalg.svd(J*scale,compute_uv=False)
    return err,sv[0]/max(sv[-1],1e-30),(sv>sv[0]*1e-5).sum()

def read(z):
    np.testing.assert_array_equal(z['leads'],['II','V1','V5'])
    np.testing.assert_array_equal(z['components'],[a+b for a in 'PQRST' for b in '+-'])
    np.testing.assert_array_equal(z['fields'],['weight_mV','midpoint_ms','spread_ms'])
    x=z['tensor'].transpose(3,0,1,2)
    if not np.isfinite(x).all() or (x[...,2]<=0).any() or int(z['sampling_hz'])!=360: raise ValueError('tensor')
    return x

def check(z,reference):
    x=read(z)
    rows=[]
    for a,b in zip(x.reshape(-1,10,3),z['baseline_mV'].T.ravel()):
        p=np.r_[a.ravel(),b]
        original=np.r_[a.reshape(5,2,3).transpose(0,2,1).ravel(),b,0.,0.]
        np.testing.assert_allclose(decode(p),reference(T,original),atol=1e-11,rtol=0)
        rows.append(verify(p))
    return rows
