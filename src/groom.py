"""Head hair grown in local transported frames. No opacity cards."""
from mesh import *

def tangent_code(p):
    # Octahedral unit tangent in the otherwise unused head anchor channel.
    t=unit(np.gradient(p,axis=1))
    t/=np.maximum(1.e-8,np.abs(t).sum(-1,keepdims=True))
    a=t[:,:,:2]
    q=np.where(t[:,:,2:3]<0,(1-np.abs(a[:,:,::-1]))*np.sign(a),a)
    b=np.rint((q*.5+.5)*1023.)
    return (b[:,:,0]+1024*b[:,:,1])[:,:,None]
def feather(m,curves,width,fall,normal,amount,steps):
    # Each guide carries four independent locks. Children inherit root bend,
    # diverging under their own weight and the changing wind at the tips.
    sample_count=46
    guides=np.stack([resample(p,sample_count) for p in curves])
    k=len(guides); root=guides[:,0]
    s=np.linspace(0,1,sample_count)[None,:,None]
    w=np.broadcast_to(width,(k,))[:,None,None]
    fwd=unit(np.gradient(guides,axis=1))
    side=np.empty_like(guides)
    side[:,0]=unit(np.cross(fwd[:,0],normal))
    for i in range(1,sample_count):
        side[:,i]=unit(side[:,i-1]-fwd[:,i]*col((side[:,i-1]*fwd[:,i]).sum(-1)))
    orth=unit(np.cross(side,fwd))
    phase=rand(0,TAU,(k,1,1)); rate=rand(4.,8.3,(k,1,1))
    gust=(s**1.30)*np.sin(s*rate+phase)
    guides+=w*(side*(.32*np.sin(6.2*s+phase)*np.sin(pi*s)+.432*gust)+orth*(.273*np.cos(rate*s+phase)*np.sin(pi*s)+.68*s**2*rand(-1.,1.,(k,1,1))))
    sag=rand(-.121,.143,(k,1,1)); guides[:,:,1]-=(sag*s**2)[:,:,0]
    T=np.linspace(0,1,steps)[None,:,None];t2=T*T
    # Divergent lengths prevent a straight line of ends across the silhouette.
    def evaluate(G,q):
        u=(np.minimum(q[:,:,0],1.)+.556*np.maximum(q[:,:,0]-1.,0.))*(sample_count-1)
        i=np.clip(u.astype('i4'),0,sample_count-2); j=np.arange(k)[:,None]
        return G[j,i]+(G[j,i+1]-G[j,i])*(u-i)[...,None]
    def rnd(a,b):return rand(a,b,(k,1,1))
    for j in range(4):
        a=rnd(-1.01,1.01);b=rnd(-.643,.687)
        l=rnd(.83,1.127); r=rnd(.163,.293)
        phi=rnd(0,TAU)
        where=rnd(.15,1.0); tone=rnd(.19,.76)
        loose=rnd(.68,1.21)
        def guide(delta,frizz):
            u=T*(l+delta)
            axis=unit(evaluate(side,u)); ort=unit(evaluate(orth,u))
            f=.462+.534*np.sin(T*pi*.87)+.199*T
            wave=(.173+.151*T)*np.sin(T*rnd(5.3,8.96)+phi)*T
            p=evaluate(guides,u)+axis*w*(a*f+wave)+ort*w*(b*f+.31*np.sin(phi+5.5*T)*T)
            p+=w*T**1.68*frizz*(axis*rnd(-1,1)+ort*rnd(-.89,.91))
            return p,axis,ort
        base,_,_=guide(-.081,.134)
        rad=w*r*(.74+.33*np.sin(pi*T))*(1-T**1.37)**1.37+.00014
        m.bundle(base,rad[:,:,0],MANE,6,seed=tone,flat=.57,lag=fall*loose,detail=-where,anchor=tangent_code(base))
        # Flyaway density is controlled independently of the core radius.
        for i in range(max(7,round(amount*.858))):
            fly=i%7==1
            tt=rnd(-.105,.135) if not fly else rnd(-.193,.244)
            p,x,y=guide(tt,.288 if not fly else 1.29)
            h=rnd(-.271,.271);b0=rnd(-.242,.242)
            alpha=rnd(0,TAU)
            p+=w*(x*(h+.077*T*np.sin(alpha+T*12.))+y*(b0+.083*T*np.cos(alpha+T*11.)))*(.741+.541*T)
            p+=.0064*(x*np.sin(T*14.321+alpha)+y*np.cos(T*8.125+alpha*1.66))*T
            free=.602 if fly else 1.
            R=free*(.00121+.0164*w)*rnd(.56,1.43)*(.99-.31*T)*(1.-T**3.12)**.724+.000035
            m.bundle(p,R[:,:,0],STRAND,3,seed=np.clip(tone+rnd(-.23,.24),.03,.974),
                lag=fall*loose*rnd(.926,1.087),detail=-where,anchor=tangent_code(p))

