"""Breakaway whorl of the western pine. Coordinates are in metres.
A shared pair of transforms is evaluated at every shutter time, including
the shadow passes. Positive Z points out of the ravine toward the observer.
"""
from mesh import *
# Short living stub, pre-weakened junction and fork that is swept free.
ROOT=V(-2.614,-.094,-2.687)
PIVOT=V(-2.046,.013,-3.009)
FORK=vec([PIVOT,[-1.947,.031,-3.061],[-1.801,.06,-3.135],
          [-1.662,.072,-3.243],[-1.493,.147,-3.369],[-1.341,.185,-3.518]])
BRUSH=7.305
TOUCH=7.35
SNAP=7.552
# Twist begins in the supporting stem. Most of the angular displacement
# concentrates in the thinner junction. The detached centre follows gravity.
def pose(t):
    age=max(t-SNAP,0.)
    u=np.clip((t-TOUCH)/(SNAP-TOUCH),0.,1.)
    theta=u*(1.18-.18*u)
    sw=.39*sin(t*1.637)+.161*sin(t*3.573+1.3)
    release=np.exp(-9.65*age)*(cos(age*32.1)+.271*sin(age*32.1))
    M=rot(-6.12*theta*release,.42*theta*release,-4.47*theta*release+sw)
    base=ROOT+M@(PIVOT-ROOT)
    joint=rot(-23.1*theta,3.5*theta,-14.42*theta+sw)
    if t<=SNAP:
        return M,base,joint,base
    old=.39*sin(SNAP*1.637)+.161*sin(SNAP*3.573+1.3)
    init=rot(-23.1,3.5,-14.42+old)
    hinge=ROOT+rot(-6.12,.42,-4.47+old)@(PIVOT-ROOT)
    center=V(.414,.065,-.251)
    world=hinge+init@center
    d=min(age,.632)
    spin=rot(-68.*d,47.*d,-149.*d)@init
    c=world+V(1.51,-.481,3.65)*d+V(-.12,-4.905,-.33)*d*d
    return M,base,spin,c-spin@center
def uniforms_at(t):
    M,base,J,p=pose(t)
    return dict(snag=M,falling=J,stubEnd=base,brokenEnd=p,joint=PIVOT,
                splitTime=SNAP,loadStart=TOUCH,atSeparation=SEPARATED,cutPose=CRACK)
_,SEPARATED,CRACK,_=pose(SNAP)

def contact_volume(head_mesh):
    # Small world-space depth field local to the cheek. Project the moving
    # bony surface every 1/120 s, including the actual scale edges. Refer to
    # the same data in the shadow pass, beauty pass and contact checks.
    from scipy.ndimage import maximum_filter, gaussian_filter
    w=head_mesh
    take=(w[:,0]<-.39)&(w[:,2]>.23)&(w[:,1]<.372)&(w[:,1]>-.92)&(w[:,6]<=4)
    points=w[take,:3]
    out=np.empty((49,96,128),dtype='f4')
    for i in range(49):
        H,B=head(7.26+i/120.)
        p=points@B.astype('f4').T+H.astype('f4')
        j=np.rint((p[:,:2]+[1.82,.214])/.01).astype('i4')
        ok=(j[:,0]>=0)&(j[:,0]<128)&(j[:,1]>=0)&(j[:,1]<96)
        a=np.full((96,128),-10.,'f4')
        np.maximum.at(a,(j[ok,1],j[ok,0]),p[ok,2])
        out[i]=gaussian_filter(maximum_filter(a,size=5),.81)
    return out

def build():
    m=Mesh(0)
    # Set the branch-specific channels after each group is lofted. No flags
    # affect the geometry or shading of the rest of the tree.
    def mark(tag):
        m.v[-1][:,13]=tag
    def twig(pts,r,tag=32,sides=10,steps=14):
        m.tube(pts,r,BARK,sides,steps,groove=.113,seed=rand(.09,.97),lag=.37)
        mark(tag)
    # Use a common rough cut ring for both sides so all outer bark edges
    # coincide up to the start of the load, even in a close-up.
    T=unit(FORK[1]-PIVOT)
    X,Y,_=frame(T)
    n=32
    a=np.arange(n+1)*(TAU/n)
    rough=rand(-.016,.028,n+1)+.018*np.cos(3*a+.63)+.022*np.sin(a-.56)
    rough[-1]=rough[0]
    D=col(np.cos(a))*X+col(np.sin(a))*Y
    seam=PIVOT+D*col(.047*(1.+.057*np.sin(9*a)+.043*np.sin(5*a+3.)))+T*col(rough)
    foot=vec([ROOT,[-2.53,-.039,-2.764],[-2.422,-.038,-2.853],
              [-2.289,-.083,-2.908],[-2.161,-.012,-2.949],PIVOT])
    for pts,radii,tag,k in [(foot,[.096,.081,.068,.06,.053,.047],31,-1),
                             (FORK,[.047,.045,.036,.026,.016,.004],32,0)]:
        p=resample(pts,35)
        m.bundle(p,prof(radii,len(p)),BARK,n,groove=.081,seed=.63)
        mark(tag)
        ring=m.v[-1].reshape(len(p),n+1,-1)
        # Align the cross-section's winding to the closest angular sample.
        idx=np.argmax((ring[k,:,:3]-PIVOT)@X)
        ids=(np.arange(n+1)-idx)%n
        ring[k,:,:3]=seam[ids]
        ring[k,:,3:6]=D[ids]
        for offset,mul in [(1,.66),(2,.311)]:
            y=k+(1 if k==0 else -1)*offset
            ring[y,:,:3]+=T*col(rough[ids]*mul)
        sign=1 if tag==31 else -1
        cut=np.stack([seam,seam-.006*D, .58*seam+.42*PIVOT-.012*sign*T,
                      .24*seam+.76*PIVOT-.016*sign*T,np.broadcast_to(PIVOT-.018*sign*T,seam.shape)])
        N=mesh_norm(cut)
        N=unit(N*np.where(N@T>=0,1.,-1.)[...,None]+T*.497)*sign
        m.add(cut,N,25,.52,a/TAU,np.linspace(0,1,5)[:,None],detail=tag)
        for i in range(11):
            j=rng.integers(n);q=seam[j]-.008*D[j]
            tooth=sign*rand(.024,.091)*T+rand(.003,.022)*D[j]
            m.tube([q-.019*sign*T,q,q+.62*tooth,q+tooth],[.009,.006,.003,.0001],25,6,8,
                   seed=rand(.16,.78),detail=tag,flat=.67)
    # A few small lateral shoots remain attached to the stump.
    twig([foot[2],[-2.396,.047,-2.892],[-2.406,.232,-2.869],[-2.295,.304,-2.972]],
         [.036,.025,.014,.001],31)
    twig([foot[3],[-2.236,-.14,-2.915],[-2.147,-.167,-2.95]], [.022,.015,.001],31)
    sprays=[]
    for root,delta,r in [
        (1,(.076,.194,.045),.018),(2,(.168,.183,.084),.023),(2,(.107,-.125,-.107),.017),
        (3,(.144,.145,.129),.021),(3,(.164,-.044,-.099),.017),
        (4,(.134,.073,.144),.016),(4,(.18,-.063,-.006),.012),(5,(.074,.077,.023),.008)]:
        q=FORK[root];b=q+.5*vec(delta)+V(-.021,-.031,.008);p=q+delta
        twig([q,b,p,p+V(.022,.051,.007)],[r,.65*r,.006,.0017],32,8,12)
        for j in range(3):
            on=b+(p-b)*(.52+.21*j)
            ang=rand(-pi,pi)
            d=unit(V(cos(ang),rand(.17,1.04),sin(ang)*.59))
            e=on+d*rand(.065,.117)
            twig([on,on*.5+e*.5-V(0,.014,0),e],[.007,.004,.001],32,5,6)
            sprays.append((e,d))
    # Pine fascicles remain attached to the falling fork. Lean the back
    # sprays away from the cheek, leaving the bare twig as the contact pad.
    for k,(o,d) in enumerate(sprays):
        X,Y,_=frame(d);count=83 if k<17 else 57
        a=rand(0,TAU,count)
        n=unit(col(np.cos(a))*X+col(np.sin(a))*Y+d*rand(.33,1.62,(count,1))+V(.16,.12,.12))
        q=o-d*rand(.004,.097,(count,1))
        p=q+n*rand(.057,.133,(count,1))
        w=rand(.0014,.0028,(count,1))
        m.bundle(np.stack([q,(p+q)*.5+V(-.004,.009,.002),p],axis=1),w*[1,.74,.054],NEEDLE,3,lag=.74,detail=32)
    # Slivers inside the fracture; several needles separate from the tuft.
    for i in range(47):
        if i<16:
            q=PIVOT+rand(-.016,.016,3)
            u=T*rand(.025,.086)+rand(-.037,.037,3);mat=25;w=rand(.0026,.0069)
        else:
            q,d=sprays[rng.integers(len(sprays))]
            u=unit(d+rand(-.64,.64,3))*rand(.047,.126);mat=NEEDLE;w=rand(.0017,.0031)
        m.bundle([q-.16*u,q+.48*u,q+u],[w,.71*w,.06*w],mat,4,seed=rand(.03,.92),anchor=i+1,detail=33)
    return m.pack()

