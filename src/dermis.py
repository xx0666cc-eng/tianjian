"""Irregular overlapping osteoderms on the actual implicit skull.
Poisson selection on the surface, local anisotropic Voronoi footprints,
followed by reprojection of every vertex onto the live distance field.
"""
from mesh import *
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

def field_scales(mesh,p,n,field,grad,origin,step,jaw=False):
    # The brow fans out to the temples. Shorter, closer grains grow along the lip.
    side=np.where(p[:,0]<0,-1.,1.)
    x,y,z=np.abs(p[:,0]),p[:,1],p[:,2]
    orbital=(p-np.stack([side*EYE[0],0*x+EYE[1],0*x+EYE[2]],1))
    orbital[:,0]*=side
    eye=((orbital@T/.431)**2+(orbital@UP/.269)**2+((orbital@N-.181)/.478)**2)**.5
    temple=smooth(.318,.68,y)*smooth(.209,.748,x)*smooth(1.72,.85,z)
    nose=smooth(1.26,2.43,z)
    center=smooth(.96,.21,x)*smooth(.22,.76,y)
    cheek=np.exp(-((y+.048-.081*x)/.193)**2)*smooth(.43,1.31,x)
    if jaw:
        mask=smooth(-.72,-.22,z)*smooth(2.439,1.751,z)*smooth(-1.07,-.73,y)*smooth(-.419,-.607,y)
    else:
        mask=smooth(-.77,-.27,z)*smooth(2.53,2.165,z)*smooth(-.437,-.309,y)*smooth(.892,1.126,eye)
        mask*=smooth(.14,.52,n[:,0]*side+n[:,1]*.94+.834*n[:,2]+.216)
    # Spatial variation is smooth over an anatomic region, and asymmetric across the face.
    und=.096*np.sin(6.17*p[:,0]+2.72*z-3.48*y)+.083*np.sin(9.81*y-2.43*x+4.83*z)
    pitch=(.106+.005*temple+.001*center+.021*cheek-.053*nose-.013*(1.-smooth(.11,.68,y)))*(1.+und)
    if jaw:pitch=.108*(1.+und+.18*np.cos(z*2.7))
    # Pack a finer grain into the long bones of the muzzle before shaping.
    bridge=smooth(1.337,1.922,z)*smooth(2.49,2.176,z)
    if not jaw:pitch*=1.-.126*bridge-.07*center
    pitch=np.clip(pitch*(.73+.27*mask),.036,.164)
    # Tangent directions stay in the animal's own coordinate system.
    dx=side*(.18+1.46*temple+1.06*cheek+.27*smooth(1.82,.64,z)+.23*center)
    dy=.24+.924*temple+.229*cheek-1.362*smooth(-.05,-.375,y)+.115*np.sin(z*4.-x*2.)
    if jaw:dy=-.52+.22*np.sin(z*2.39+1.2)
    flow=np.stack([dx,dy,-.93+.37*cheek-.19*nose],-1)
    flow=unit(flow-n*col(np.sum(flow*n,axis=1)))
    stretch=1.27+1.282*center+1.49*temple+.861*cheek-.247*nose-.269*bridge+.312*smooth(-.088,-.365,y)
    fold=smooth(.739,1.16,x)*smooth(.137,-.056,y)*smooth(-.65,-.442,y)
    pitch*=1.-.246*fold
    stretch=stretch*(1.-fold)+1.63*fold
    if jaw:stretch=1.04+.28*smooth(1.86,.65,z)
    # Include a narrow border of unseen seeds to clip the visible patches gracefully.
    valid=np.flatnonzero(mask>.037)
    if not len(valid):return
    X=p[valid]; A=n[valid]; R=pitch[valid]; D=flow[valid]; S=stretch[valid]
    tree=cKDTree(X)
    open_mask=np.ones(len(X),bool)
    chosen=[]
    for i in rng.permutation(len(X)):
        if not open_mask[i]:continue
        chosen.append(i)
        j=np.asarray(tree.query_ball_point(X[i],R[i]*2.19))
        rel=X[j]-X[i]
        metric=np.sum(rel*rel,axis=1)+(rel@D[i])**2*(1./S[i]**2-1.)
        open_mask[j[metric<(.435*(R[i]+np.minimum(R[j],R[i]*1.25)))**2]]=False
    idx=valid[chosen]; P=p[idx]; A=n[idx]; D=flow[idx]; R=pitch[idx]
    L=stretch[idx];g=mask[idx]; k=len(P)
    B=unit(np.cross(A,D))
    a=rand(-.087,.087,k)
    D=unit(D+B*col(a))
    B=unit(np.cross(A,D))
    # Intersection of each polar ray with the bisectors of its surface neighbours.
    # This produces individual footprints with shared seams, no UV rows or mirror copies.
    nn=cKDTree(P).query(P,k=min(23,k))[1][:,1:]
    rel=P[nn]-P[:,None,:]
    dx=np.einsum('ijk,ik->ij',rel,B);dy=np.einsum('ijk,ik->ij',rel,D)
    dz=np.einsum('ijk,ik->ij',rel,A)
    sz=(dx*dx+(dy/L[:,None])**2+.56*dz*dz)*.5
    nphi=20
    th=np.linspace(0,TAU,nphi,endpoint=False)[None,:]+rand(-.145,.145,(k,1))
    u=np.cos(th);v=np.sin(th)
    dot=dx[:,:,None]*u[:,None,:]+(dy/L[:,None])[:,:,None]*v[:,None,:]
    t=np.min(sz[:,:,None]/np.maximum(dot,1e-7),axis=1)
    t=np.clip(t,R[:,None]*.319,R[:,None]*.855)
    t=.76*t+.12*(np.roll(t,1,1)+np.roll(t,-1,1))
    # Short trailing overlap, eased roots, individual keratin ridges and occasional nicks.
    phase=rand(0,TAU,(k,1))
    t*=1.204+.044*np.sin(th*3.+phase)+.021*np.cos(th*5.-phase)
    elev=(.096+.057*temple[idx]+.048*cheek[idx]+.035*center[idx])*R*g*rand(.71,1.29,k)
    if jaw:elev*=.79
    radial=np.array([0,.19,.39,.58,.738,.821,.889,.931,.974,1.012,1.039])[None,:,None]
    uv=u[:,None,:]*radial;vv=v[:,None,:]*radial
    sx=t[:,None,:]*uv*(1.-.179*vv**2-.146*vv)
    sy=t[:,None,:]*L[:,None,None]*vv+R[:,None,None]*(.197*radial**2+.138*vv+.014+.21*vv**3)
    sx+=.062*sy*np.sin(phase[:,None,:])
    X=P[:,None,None,:]+B[:,None,None,:]*sx[...,None]+D[:,None,None,:]*sy[...,None]
    def sample(grid,X):return map_coordinates(grid,((X-origin)/step).reshape(-1,3).T,order=1,mode='nearest').reshape(X.shape[:-1])
    G=np.stack([sample(q,X) for q in grad],-1)
    F=sample(field,X)
    gsize=np.maximum(.58,np.linalg.norm(G,axis=-1))
    G=unit(.82*unit(G)+.18*A[:,None,None,:])
    # At a tight fold refine the closest-surface projection, then shorten
    # any plate whose free edge would turn through the opposite tangent.
    crossed=np.min((G*A[:,None,None,:]).sum(-1),axis=(1,2))
    protect=.39+.61*smooth(.27,.831,crossed)
    X=P[:,None,None,:]+(X-P[:,None,None,:])*protect[:,None,None,None]
    for _ in range(2):
        G=np.stack([sample(q,X) for q in grad],-1)
        F=sample(field,X)
        gsize=np.maximum(.64,np.linalg.norm(G,axis=-1))
        G=unit(.91*unit(G)+.09*A[:,None,None,:])
        X-=G*np.clip((F/gsize)[...,None],-.053,.053)
    elev*=.49+.51*protect
    notch=.13*np.exp(-((np.sin(th*1.5+phase)*4.4)**2))*rand(.1,1.,(k,1))
    crown=.789+.072*np.cos(uv*3.95)+.159*np.exp(-19.*(uv+.125*np.sin(phase[:,None,:]))**2)
    crown+=.62*vv-.107*radial**2+.05*np.sin(uv*8.+vv*1.46+phase[:,None,:])
    crown-=1.475*smooth(.841,1.039,radial)+notch[:,None,:]*radial**3
    crown-=.46*smooth(.06,.94,-vv)
    h=elev[:,None,None]*crown-.00129
    X+=G*h[...,None]
    def close(a):return np.concatenate([a,a[:,:,:1]],axis=2)
    X=close(X)
    nm=unit(np.cross(np.roll(X[:,:,:-1],-1,axis=2)-np.roll(X[:,:,:-1],1,axis=2),np.gradient(X[:,:,:-1],axis=1)))
    nm*=np.where((nm*G).sum(-1,keepdims=True)<0,-1,1)
    nm[:,0]=G[:,0]
    nm=unit(nm*.75+.25*G)
    mesh.add(X,close(nm),SCALE,rand(0,1,(k,1,1)),close(uv),close(vv),detail=3)

