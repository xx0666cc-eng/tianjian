"""Vectorized lofts, tube bundles, individual scutes and implicit sculpt utilities."""
from motion import *
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation
from functools import lru_cache
rng=np.random.default_rng(782009)
rand=rng.uniform
TAU=2*pi
SKIN,LOWER,SCALE,BROW,HORN,RING,EYEGLASS,LID,CREASE,MANE,WHISKER,NOSEPAD,EAR,TOOTH,UNDER,STONE,BARK,NEEDLE,GRASS,MTN,RIDGE,VELVET,STRAND=range(1,24)
def vec(a):return np.asarray(a,float)
def col(a):return np.asarray(a)[...,None]
def resample(p,n):
    p=vec(p)
    return make_interp_spline(np.linspace(0,1,len(p)),p,k=min(3,len(p)-1))(np.linspace(0,1,n))
def prof(p,n):
    return np.interp(np.linspace(0,1,n),np.linspace(0,1,len(p)),p)
def mesh_norm(P):
    return unit(np.cross(np.gradient(P,axis=-2),np.gradient(P,axis=-3)))
@lru_cache(None)
def faces1(m,n):
    i=(np.arange(m-1)[:,None]*n+np.arange(n-1)[None,:]).ravel()
    return (i[:,None]+np.array([[0,1,n,1,n+1,n]])).reshape(-1,3).astype('u4')
def gridfaces(size):
    count,m,n=int(np.prod(size[:-2])),size[-2],size[-1]
    f=faces1(m,n)
    if count==1:return f
    return (f[None,:,:]+(np.arange(count,dtype='u4')*(m*n))[:,None,None]).reshape(-1,3)
class Mesh:
    def __init__(self,space=1):self.space=space;self.v=[];self.f=[];self.offset=0
    def add(self,P,N,mat,seed=.5,u=0,v=0,anchor=-1,lag=0,detail=0,faces=None,space=None):
        shape=P.shape[:-1]
        A=np.empty((*shape,14),'f4')
        A[...,:3]=P;A[...,3:6]=N
        for j,x in enumerate((mat,seed,u,v,self.space if space is None else space,anchor,lag,detail)):
            A[...,6+j]=x
        I=gridfaces(shape) if faces is None else faces
        self.v.append(A.reshape(-1,14))
        self.f.append(I.reshape(-1).astype('u4')+np.uint32(self.offset));self.offset+=A.size//14
    def pack(self):
        a,b=np.concatenate(self.v),np.concatenate(self.f)
        self.v.clear();self.f.clear()
        return a,b
    def bundle(self,P,R,mat,sides=8,seed=None,lag=0,orient=None,flat=1,anchor=-1,detail=0,space=None,groove=0):
        P=vec(P)
        if P.ndim==2:P=P[None,...]
        k,m=P.shape[:2]
        if seed is None:seed=rand(0,1,(k,1,1))
        t=unit(np.gradient(P,axis=1))
        if orient is None:
            # Rotation-minimizing frame along each curve
            A=np.zeros_like(P)
            A[:,0]=unit(np.cross(t[:,0],np.eye(3)[np.argmin(abs(t[:,0]),axis=1)]))
            for j in range(1,m):
                A[:,j]=unit(A[:,j-1]-t[:,j]*col((A[:,j-1]*t[:,j]).sum(-1)))
        else:A=unit(np.cross(t,vec(orient)))
        B=np.cross(t,A)
        a=np.linspace(0,TAU,sides+1)[None,None,:]
        x,y=np.cos(a)[...,None],np.sin(a)[...,None]
        D=x*A[:,:,None,:]+y*B[:,:,None,:]*flat
        N=unit(x*A[:,:,None,:]+y*B[:,:,None,:]/flat)
        u=np.linspace(0,1,m)[None,:,None]
        R=np.broadcast_to(R,(k,m))
        G=1+groove*(np.sin(a*7+.9*u)+.57*np.cos(13*a-u*3)+.65*np.sin(49*u+.7*np.sin(a*3)))
        Q=P[:,:,None,:]+D*(R[:,:,None]*G)[...,None]
        N=unit(N-t[:,:,None,:]*(np.gradient(R,axis=1)/np.maximum(1e-7,np.linalg.norm(np.gradient(P,axis=1),axis=2)))[:,:,None,None])
        self.add(Q,N,mat,seed,a/TAU,u,anchor,lag*u**1.65,detail,space=space)
    def tube(self,p,r,mat,sides=12,steps=20,**kw):
        self.bundle(resample(p,steps),prof(r,steps),mat,sides,**kw)
    def ellipse(self,o,axes,mat,orient=None,m=18,n=32,seed=.5,**kw):
        a,b=np.meshgrid(np.linspace(0,TAU,n+1),np.linspace(-pi/2,pi/2,m))
        N=np.stack([np.cos(a)*np.cos(b),np.sin(b),np.sin(a)*np.cos(b)],-1)
        P,N=N*axes,unit(N/axes)
        if orient is not None:P=P@orient.T;N=N@orient.T
        self.add(P+o,N,mat,seed,a/TAU,b/pi+.5,**kw)
    def shields(self,center,out,right,back,w,h,thick,mat=SCALE,m=9,n=9,anchor=-1,tilt=.22,style=0,seed=None):
        # Each scute has a buried root, vaulted crown, hard bevel, turned free edge.
        k=len(center)
        if k<1:return
        C,A,B,D=[v[:,None,None,:] for v in (center,out,right,back)]
        u,v=np.meshgrid(np.linspace(-1,1,n),np.linspace(0,1,m))
        r=rand(0,1,(k,1,1)) if seed is None else seed
        x=u[None,...]*(.86+.16*np.sin(v*pi)-.09*v)
        gy=.34+.055*(r-.5)+style*.04
        y=(v[None,...]-.49)-gy*(np.abs(x)**1.58-.28)*(.5+.5*v)+.027*(r-.5)*x
        z=(.72+.31*(1-x*x)+.16*np.exp(-38*x*x)+v*tilt-1.02*(1-v)**4-.65*np.abs(u)**10-.58*v**14)
        w,h,thick=[np.broadcast_to(q,(k,))[:,None,None,None] for q in (w,h,thick)]
        P=C+B*(w*x[...,None])+D*(h*y[...,None])+A*(thick*z[...,None]-.47*(w*x[...,None])**2-.13*(h*y[...,None])**2)
        N=mesh_norm(P);N*=np.where((N*A).sum(-1,keepdims=True)<0,-1,1)
        self.add(P,unit(.9*N+.1*A),mat,r,x,v,anchor,detail=style)
def frame(n):
    n=unit(vec(n)); a=unit(np.cross(V(0,1,0),n))
    return a,np.cross(n,a),n
def sweep_ellipsoid(m,o,a,b,c,mat,**kw):
    axes=vec([a,b,c]);m.ellipse(o,np.linalg.norm(axes,axis=-1),mat,unit(axes).T,**kw)

