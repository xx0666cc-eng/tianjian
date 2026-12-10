"""World-space granite, cliff pine and receding weathered massifs."""
from mesh import *
from scipy.ndimage import map_coordinates, gaussian_filter,zoom
def fbm(P,k=5,start=0):
    a=np.zeros_like(P[...,0])
    for i in range(start,k+start):
        f=2.01**i
        a+=map_coordinates(rng.standard_normal((34,)*P.shape[-1]),np.moveaxis(P*f,-1,0),order=1,mode="grid-wrap")/f**.91
    return a
def rock(m,o,size,turn,fac=16,detail=.079,seed=None):
    u,v=np.meshgrid(np.linspace(0,TAU,fac*2+1),np.linspace(-pi/2,pi/2,fac+1))
    p=np.stack([np.cos(u)*np.cos(v),np.sin(v),np.sin(u)*np.cos(v)],-1)
    A=rot(*turn)
    # block weathering with shear, stepped bedding and joint planes
    p=np.sign(p)*np.abs(p)**rand(.51,.74)
    q=p.copy()
    for j in range(9):
        n=unit(rand(-1,1,3))
        q-=n*col(np.maximum(0,q@n-rand(.77,1.18)))
    q+=col(fbm(q*1.8,5)*detail)*(q+.15)
    q[...,0]+=.127*q[...,1]
    q[...,1]+=.058*np.sin(6*q[...,0]+q[...,2])+.012*np.floor(6*q[...,1]+q[...,0])
    Q=(q*size)@A.T+o
    N=-mesh_norm(Q)
    N[:,0]=N[:,-1]=unit(N[:,0]+N[:,-1])
    N[0]=-(A[:,1]);N[-1]=A[:,1]
    m.add(Q,N,STONE,rand(.03,.94) if seed==None else seed,u,v)
def cliff():
    m=Mesh(0)
    rock(m,[1.415,-1.477,-2.294],[1.244,1.087,.798],[-8,6,10],64,.075,.52)
    rock(m,[1.009,-.999,-1.687],[.618,.533,.496],[-7,4,18],41,.054,.39)
    rock(m,[.568,-1.305,-1.82],[.535,.535,.622],[28,1,19],35,.075,.46)
    rock(m,[-1.896,-1.617,-2.474],[.943,.774,.826],[6,8,0],45,.067,.71)
    rock(m,[-1.47,-1.149,-2.872],[.529,.408,.672],[28,-18,-13],35,.071,.63)
    rock(m,[-.65,-2.223,-1.977],[1.77,.652,1.432],[4,1,1],71,.068,.33)
    # a ledge with angular scree, broken veins and fine gravel
    x,z=np.meshgrid(np.linspace(-2.3,2.18,162),np.linspace(-3.37,-.06,125))
    y=-1.477+fbm(np.stack([x,z],-1)*2,6)*.062-.34*smooth(2.87,3.36,-z)
    P=np.stack([x,y,z],-1)
    m.add(P,mesh_norm(P),STONE,.36)
    for i in range(466):
        ix=rng.integers(13,117);iz=rng.integers(10,65)
        o=P[iz,ix];r=.007+.121*rng.random()**4.3
        rock(m,o,[r,.58*r,r*.8],rand(-31,31,3),6 if r>.038 else 4,.093)
    for j in range(79):
        p=P[rng.integers(11,39),rng.integers(43,79)]
        r=rand(.014,.067)
        rock(m,p,[r,.64*r,r*.8],rand(-39,39,3),6,.073)
    line=[];rad=[]
    for j in range(34):
        o=P[rng.integers(13,42),rng.integers(9,118)]+[0,-.016,0]
        for i in range(19):
            x=rand(-.083,.083);z=rand(-.075,.075);h=rand(.073,.228)
            line.append([o,o+V(x*.6,h*.49,z*.6),o+V(x*1.41+.039,h*.84,z),o+V(x*2+.06,h,z*1.68)])
            rad.append([.0036,.003,.002,.0001])
    m.bundle(line,rad,GRASS,3,lag=.36)
    # The rim of the western crag hides the glint until the supraorbital ridge passes.
    rock(m,[-1.763,-.869,-2.741],[.334,.237,.313],[11,4,8],29,.065,.485)
    rock(m,[-1.542,-.793,-2.735],[.179,.167,.214],[14,-10,18],18,.069,.427)
    return m.pack()
def pine():
    m=Mesh(0)
    def wood(p,r,w=0,steps=28,sides=11):
        m.tube(p,r,BARK,sides,steps,groove=.111,lag=w,seed=rand(0,1))
    # root socket is embedded in the crag, western branch hangs over the valley
    wood([[-2.48,-1.48,-2.27],[-2.16,-.754,-2.38],[-1.968,-.395,-2.586],[-1.893,-.083,-2.708],[-1.99,.23,-2.82],[-2.265,.51,-3.041],[-2.24,.837,-3.083],[-1.995,1.092,-3.28],[-1.792,1.36,-3.44]],[.247,.184,.15,.139,.116,.087,.074,.039,.005],steps=52,sides=23)
    for s in (-1,1):
        wood([[-2.04,-.52,-2.5],[-1.861,-.74,-2.414],[-1.63,-.814,-2.28],[-1.45,-.926,-2.034+s*.2]],[.121,.08,.052,.012],sides=12)
    branches=[
       [[-1.891,-.12,-2.69],[-1.733,-.047,-2.807],[-1.471,-.09,-3.013],[-1.291,-.006,-3.066],[-1.144,.046,-3.136]],
       [[-1.942,.117,-2.735],[-1.717,.34,-2.909],[-1.56,.346,-3.073],[-1.375,.413,-3.204],[-1.261,.587,-3.328]],
       [[-2.073,.31,-2.93],[-2.018,.56,-3.186],[-1.805,.657,-3.364],[-1.646,.815,-3.412]],
       [[-2.251,.73,-3.058],[-2.106,.853,-3.381],[-1.787,.916,-3.524],[-1.532,1.055,-3.57]],
       [[-2.226,.735,-3.108],[-2.365,1.03,-3.079],[-2.326,1.232,-3.17],[-2.204,1.35,-3.16]],
       [[-1.954,-.193,-2.62],[-2.034,.008,-2.454],[-2.213,.079,-2.42],[-2.206,.24,-2.42]],
       [[-2.011,1.033,-3.255],[-2.042,1.204,-3.358],[-1.804,1.358,-3.464],[-1.763,1.52,-3.611]],
       [[-2.163,-.676,-2.43],[-1.937,-.508,-2.566],[-1.747,-.571,-2.625],[-1.589,-.522,-2.861],[-1.319,-.42,-2.924]]]
    tips=[];roots=[]
    for j,b in enumerate(branches):
        if j==0:continue  # replaced by the articulated fork below
        wood(b,[.089,.054,.037,.022,.004],.23)
        path=resample(b,12)
        for i in range(3,12):
            base=path[i]
            g=unit(V(rand(.26,.99),rand(-.15,.66),(-1)**i*rand(.57,1.21)))
            L=rand(.167,.482)
            end=base+L*g+V(0,.061,0)
            wood([base,base+.44*L*g+V(0,-.026,0),end,end+V(.021,.057,-.039)],[.019,.013,.007,.002],.56,10,6)
            for k in range(4):
                a=rand(0,TAU)
                f=rand(.453,1.1)
                q=base+f*(end-base)
                d=unit(V(cos(a),rand(.41,1.28),sin(a)))
                s=q+d*rand(.081,.226)
                roots.append([q,q+d*.046,s])
                tips.append([s,d])
    m.bundle(roots,[.005,.003,.0008],BARK,4,lag=.7)
    # Fascicles spiral around last year's shoots. A spray is built of individual needles.
    arr=vec(tips)
    for batch in np.array_split(arr,5):
        n=102
        C=np.repeat(batch[:,0],n,axis=0)
        A=np.repeat(batch[:,1],n,axis=0)
        F=unit(np.cross(A,[0,1,0]));G=np.cross(A,F);k=len(C)
        ang=np.arange(k)*2.39996+rand(-.2,.2,k)
        ht=rand(0,1,(k,1))
        D=unit(F*col(np.cos(ang))+G*col(np.sin(ang))+A*(.22+ht*1.18)+V(.04,.17,.01))
        L=rand(.055,.135,(k,1))
        Q=C-A*(1-ht)*.133
        W=rand(.00087,.00261,(k,1))
        m.bundle(np.stack([Q,Q+D*L*.51+V(0,.005,0),Q+D*L],axis=1),W*np.array([1,.782,.041]),NEEDLE,3,lag=.89)
    v,f=m.pack()
    v[:,0]-=.57*smooth(-.91,-.16,v[:,1])+.155
    # Growing over the void. Leave a compliant crown behind the breakaway whorl.
    tips=smooth(-2.482,-1.613,v[:,0])*smooth(-.57,.242,v[:,1])
    v[:,0]-=.185*tips
    v[:,2]+=.117*tips
    from breakage import build
    b,faces=build()
    return np.vstack([v,b]),np.r_[f,faces+np.uint32(len(v))]
def peaks():
    m=Mesh(0)
    # Sharp granite teeth above the cloud deck. Multiple independent depth ranges.
    for j,(depth,base,hscale) in enumerate([(32,-9.6,12.9),(65,-12.1,22.3),(126,-17.6,34.5),(238,-21,46.3)]):
        a,b=np.meshgrid(np.linspace(-1.54,1.54,641),np.linspace(-.11,.39,124))
        u=np.stack([a*4.7,b*5.8],-1)
        w=fbm(u*.88,6)
        q=u+col(.34*w)*V(.31,.27)
        h=.42*fbm(q*.93,6)+.19*fbm(q*2.22,6)
        h=.52+.46*np.tanh(1.63*h)+.031*fbm(u*6.12,4)
        h+=.087*(1-np.abs(fbm(q*2.21,6)))
        env=np.clip(1.29-np.abs((b-.134)*4.8),0,1)
        if j==0:
            env*=.47+.74*smooth(.09,.69,np.abs(a+.02))
        h=h*env
        x=a*depth+depth*.007*fbm(q*1.85,4)
        z=-(depth*(1+b))+.04*depth*fbm(u*.77,5)
        y=base+hscale*h-depth*.034
        P=np.stack([x,y,z],-1)
        N=mesh_norm(P)
        N=np.where(N[...,1:2]<0,-N,N)
        m.add(P,N,MTN,rand(.24,.61),h,b)
    return m.pack()
