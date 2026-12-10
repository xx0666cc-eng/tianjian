"""Common craniofacial deformation for the skull, dermis, tendrils and their roots.
Reference coordinates are metres. Local orbital centres remain unchanged.
"""
import numpy as np
from motion import smooth

def frame_shape(p):
    x,y,z=p.T
    u=abs(x)
    snout=smooth(1.41,2.74,z)
    root=smooth(-.79,.66,z)
    dx=x*(.092*root*smooth(.051,-.529,y)*(1.-snout)-.032*snout)
    # The maxilla is deep; the mandible underneath it is comparatively thin.
    # Drape the mouth corners instead of raising the lip at both ends.
    low=smooth(.075,-.516,y)
    f=low*root
    dy=-f*(.202-.084*snout)+.096*root*smooth(-.46,-.977,y)
    dy+=.114*smooth(.558,1.127,y)*smooth(1.97,.841,z)*smooth(-1.19,.328,z)
    dy+=.013*smooth(1.81,2.37,z)+.026*smooth(2.619,2.891,z)
    dy-=.021*snout*smooth(.15,.369,u)
    dz=.161*np.maximum(z-1.585,0)*smooth(1.4,1.94,z)
    dz+=.052*root*smooth(.03,-.427,y)*smooth(2.39,1.05,z)
    # Paired but not bilaterally copied. Small deviations on bone and muscle.
    dx+=.018*np.sin(3.11*z+1.23*y)*snout
    dy+=.014*np.sin(4.4*x+.8*z)*root*(1.-smooth(.09,.255,y))
    # Transform only the premaxilla and the long internasal table. The mobile
    # alae retain their own curvature. Keep the globes and canthi registered.
    orbital=np.exp(-((u-1.157)/.445)**4-((y-.355)/.413)**4-((z-1.012)/.51)**4)
    orbital=np.maximum(orbital,1.-smooth(.937,1.623,((u-1.358)**2/.348**2+(y-.346)**2/.331**2+(z-.962)**2/.531**2)**.5))
    front=smooth(1.23,2.32,z)
    jaw=smooth(.014,-.557,y)*smooth(-.65,.791,z)
    shell=smooth(.71,1.84,u)*smooth(-1.54,.131,z)
    dx-=(x+dx)*((.153*shell+.083*jaw)*(1.-front)+
        front*(.232+.054*smooth(2.585,2.89,z)-.04*np.exp(-((z-2.553)/.11)**2)))*(1.-orbital*.963)
    # The malar blade flares behind the orbit then turns inward at the
    # cheek muscle. Its cast shadow gives an oblique plane on the face.
    blade=np.exp(-((y-.057-.27*(u-1.41))/.191)**2)*smooth(.931,1.746,u)*smooth(-.263,.268,z)
    dx+=x*(.146*blade-.031*jaw*smooth(1.42,.865,z))
    dy+=.037*blade
    # Narrow bridge high on the nose; keep a muscular ledge above the mouth.
    dx-=x*.128*smooth(1.35,1.918,z)*smooth(2.57,2.22,z)*smooth(-.205,.281,y)
    dz+=.509*(z-1.37)*smooth(1.325,1.918,z)-.537*(z-2.493)*smooth(2.273,2.702,z)
    dz-=.118*smooth(-.344,-.628,y)*smooth(2.05,2.79,z)
    dz-=.191*smooth(1.34,1.927,u)*smooth(-1.,.396,z)
    dy-=.091*front+.025*np.exp(-((z-2.24)/.216)**2)*smooth(-.22,.14,y)
    dy+=front*(.046*smooth(-.27,-.635,y)-.091*y-.061*smooth(-.159,-.41,y))
    dy+=.094*smooth(.96,1.98,u)*smooth(.393,.964,y)*root
    dy-=.04*smooth(.861,1.539,u)*jaw
    dy+=.051*jaw*smooth(1.18,2.05,z)*smooth(2.66,2.26,z)
    return np.column_stack([x+dx,y+dy,z+dz])

def fit_cranium(v,f):
    # Inverse transpose locally. A smooth change of frame also bends every
    # rigidly attached scale root; the result is static for the entire take.
    for start in range(0,len(v),95000):
        w=v[start:start+95000]
        mask=~np.isin(w[:,6],[5,6,7,8,9,13,24])
        p=w[mask,:3].astype('f8')
        if len(p)==0: continue
        n=w[mask,3:6]
        q=frame_shape(p)
        a,b,c=[(frame_shape(p+e)-q)*10000. for e in np.eye(3)*.0001]
        N=np.cross(b,c)*n[:,0:1]+np.cross(c,a)*n[:,1:2]+np.cross(a,b)*n[:,2:3]
        w[mask,:3]=q
        w[mask,3:6]=N/np.maximum(1.e-8,np.linalg.norm(N,axis=1,keepdims=True))
    # The facial crease and the interior of each nostril follow the skin.
    i=np.where((v[:,6]==9)&(v[:,7]<.5))[0]
    v[i,:3]=frame_shape(v[i,:3])
    return v,f

