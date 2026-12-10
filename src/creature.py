"""Flow fields for the paired silver mane, jaw beard and spinal crest. Articulated body."""
from mesh import *
from groom import feather
from anatomy import fit_cranium
def locks(m,curves,width,fall,normal,amount=15,steps=23):
    if m.space==1:
        feather(m,curves,width,fall,normal,amount,max(23,steps+3))
        return
    C=np.stack([resample(p,steps) for p in curves])
    k=len(C);t=np.linspace(0,1,steps)[None,:,None]
    forward=unit(np.gradient(C,axis=1));w=unit(np.cross(forward,normal));n=unit(np.cross(w,forward))
    r=np.broadcast_to(width,(k,))[:,None,None];phi=rand(0,TAU,(k,1,1))
    C+=r*(.26*np.sin(8*t+phi)*w+.227*np.sin(7*t+phi+2.9)*n)*np.sin(pi*t)
    shape=(.47+.53*np.sin(pi*t**.79))*(1-t**1.39)**.87+.003
    m.bundle(C,(r*shape)[:,:,0],MANE,9,flat=.36,orient=normal,lag=fall,groove=.043)
    for j in range(amount):
        a=rand(-1.16,1.16,(k,1,1));b=rand(-.5,.68,(k,1,1))
        phase=rand(0,TAU,(k,1,1))
        fly=(1 if j<amount*.7 else 2.2)
        D=C+r*((a*w+b*n)*(shape+.24*t)+t**1.51*fly*(w*rand(-.79,.79,(k,1,1))+n*rand(-.65,.65,(k,1,1)))+.168*fly*np.sin((9+2.1*a)*t+phase)*np.sin(pi*t)*w)
        D+=forward*r*t*t*rand(-1.64,1.74,(k,1,1))
        R=(.00187+r*.028)*rand(.47,1.34,(k,1,1))*(1-t**2.33)**.73+.00009
        m.bundle(D,R[:,:,0],STRAND,3,lag=fall*rand(.82,1.17,(k,1,1)))
def head_hair():
    m=Mesh()
    for s in [1,-1]:
        M=V(s,1,1)
        # Distinct natural parts around the ear, a window over the neck,
        # then two long comma-shaped falls. Each group shares its centreline.
        def fan(keys,count,width,amount,flex,axis,length=.168):
            curves=[];w=[]
            for i in range(count):
                a=vec(keys)
                t=np.linspace(0,1,len(a))
                f=(i+.5)/count-.5
                u=f+rand(-.106,.107)
                a[:,1]+=u*(.169+.223*np.sin(np.pi*t))+.046*np.sin(5.43*t+i)+.053*np.sin(10.4*t+f*4.3+s)*np.sin(np.pi*t)
                a[:,2]+=u*length+rand(-.043,.04)+.044*np.cos(t*5.1+.61*i)
                a[:,0]+=u*.128+rand(-.04,.048)+.057*np.sin(5.9*t+2.6*u+s)
                a[:,1]+=.18*t**2*np.sin(f*7.1+.76*s+keys[-1][1])
                a[:,0]+=t**1.94*rand(-.176,.217)
                a[:,2]+=t**1.85*rand(-.255,.236)
                curves.append(a*M);w.append(width*rand(.71,1.21))
            locks(m,curves,w,flex,vec(axis)*M,amount,23)
        fan([[1.172,.608,.454],[1.496,.742,.061],[1.819,1.27,-.44],[2.329,1.391,-1.09],
             [2.862,1.154,-1.819],[3.381,1.086,-2.553],[3.862,1.408,-3.154]],13,.151,17,.74,[.33,.73,.62])
        fan([[1.227,.219,.424],[1.464,.399,.227],[1.912,.81,-.29],[2.466,1.041,-.947],
             [3.044,.724,-1.569],[3.584,.697,-2.26],[4.121,1.012,-2.782]],12,.131,17,.83,[.77,.61,.31])
        fan([[1.21,-.26,.221],[1.463,-.302,-.117],[1.844,-.258,-.586],[2.351,-.524,-1.115],
             [2.84,-.803,-1.52],[3.439,-.667,-2.085],[3.86,-.35,-2.786]],12,.14,17,.788,[.31,.46,.854])
        fan([[1.026,-.556,.307],[1.368,-.644,.117],[1.929,-1.005,-.326],[2.513,-1.138,-.877],
             [3.033,-.979,-1.46],[3.541,-.978,-2.06],[4.005,-1.267,-2.731]],13,.146,14,.86,[.64,.33,1.])
        # Brushed forehead and a directional tuft above the outer canthus.
        fan([[.41,.906,.718],[.573,1.174,.308],[.848,1.346,-.301],[1.145,1.389,-.93],
             [1.511,1.308,-1.562],[1.728,1.561,-2.115]],11,.091,15,.402,[.73,.49,.18],.31)
        fan([[.91,.746,.849],[1.236,.964,.676],[1.573,1.214,.316],[1.971,1.413,-.26],
             [2.376,1.394,-.852],[2.62,1.604,-1.422]],10,.092,16,.486,[.284,.68,.8])
        fan([[1.24,.451,.638],[1.518,.406,.589],[1.821,.597,.428],[2.192,.887,.071],
             [2.572,.967,-.277],[3.016,.889,-.726],[3.491,1.206,-1.162]],10,.093,17,.662,[.41,.67,1.])
        fan([[1.079,-.347,.16],[1.374,-.519,.223],[1.862,-.714,-.024],[2.354,-.929,-.403],
             [2.782,-.923,-.802],[3.238,-.709,-1.26]],10,.109,16,.732,[.24,.56,.95])
        fan([[1.283,.024,.447],[1.487,.171,.342],[1.675,.269,.071],[2.187,.466,-.281],
             [2.76,.43,-.745],[3.132,.615,-1.33]],7,.081,14,.69,[.42,.55,.78],.251)
        # Soft short fibres under the jaw lengthen toward the central beard.
        curls=[]
        for i in range(24):
            f=i/23
            x=.017+.944*f;y=-.481-.253*np.sin(f*2.09);z=2.41-2.011*f
            L=rand(.63,.99)+.602*np.exp(-f*5.7)+.2*sin(10.*f+s)
            curls.append(vec([[x,y+.111,z],[x+.061,y-.072,z-.111],[x+.083+.227*sin(f*4.1),y-.344*L,z-.389],
                [x+.411+.239*sin(f*5.8),y-.629*L,z-.871*L-.111],[x+.618+.469*f,y-.69*L+.075*sin(3.9*f),z-1.186*L],
                [x+.871+.721*f,y-.54*L+rand(-.135,.139),z-1.642*L]])*M)
        locks(m,curls,rand(.038,.084,len(curls)),.864,M*V(.71,-.21,.73),14,21)
        # main maxillary tendril and its silver filaments
        shape=vec([[.293,-.186,2.356],[.438,-.231,2.341],[.564,-.354,2.305],[.827,-.49,2.183],[1.269,-.671,1.961],[1.971,-.831,1.512],[2.749,-.826,1.11],[3.493,-.522,.387],[4.096,-.118,-.294],[4.367,.417,-.93]])*M
        shape[:,1]+=.116*(s-1)*np.linspace(0,1,len(shape))
        m.tube(shape,[.023,.017,.013,.012,.009,.007,.005,.004,.002,.00023],WHISKER,17,102,lag=1.304,detail=1)
        for i in range(4):
            arc=shape[:6]+rand(-.055,.055,(6,3))*np.linspace(0,1,6)[:,None]
            m.tube(arc,[.006,.004,.002,.001,.0001],STRAND,5,42,lag=.465,detail=1)
        # sensor hairs along the lip
        for i in range(17):
            f=i/17;z=2.452-.802*f;x=.284+.209*f+rand(-.036,.025);y=rand(-.296,-.162)
            L=rand(.338,.821)
            m.tube(vec([[x,y,z],[x+L*.32,y-.068,z+.021],[x+L*.71,y-.191,z-.112],[x+L,y-rand(.269,.63),z-L*1.141]])*M,[.002,.00119,.00076,.00009],STRAND,4,13,lag=.36,detail=1)
    curls=[]
    for j in range(16):
        x=rand(-.49,.461);z=rand(-.62,.462);h=rand(.234,.524)
        curls.append([[x,.838,z],[x*1.04,1.079,z-.252],[x*1.1,1.116+.53*h,z-.688],
                       [x*1.26,1.047+.768*h,z-1.186],[x*1.481,.88+h,z-1.691],[x*1.68,.72+h,z-2.271]])
    locks(m,curls,rand(.071,.123,len(curls)),.644,V(0,1,.228),12,20)
    # Windswept finer fibres cross the midline under the chin, breaking up the parting.
    curls=[]
    for j in range(15):
        x=rand(-.207,.219); z=rand(2.037,2.469)
        dy=rand(.69,1.294); h=rand(-.31,.212);k=rand(-.04,.148)
        curls.append([[x,-.492,z],[x+k*.46,-.693,z-.082],
                      [x+.038+h*.21,-.643-.37*dy,z-.223],
                      [x+h*.73-.071,-.66-.74*dy,z-.657],
                      [x+h-.19,-.54-dy,z-1.283+rand(-.21,.247)]])
    locks(m,curls,rand(.034,.073,len(curls)),.907,V(.21,-.618,.898),10,22)
    return fit_cranium(*m.pack())
def radius(s):
    return np.interp(s,[0,1.1,2.95,5.3,10,14,25,36,43,56,68,75,81,84],[1.062,1.091,.93,.84,.952,.932,.767,.66,.678,.495,.33,.184,.079,.006])
def body():
    m=Mesh(2)
    a,z=np.meshgrid(np.linspace(0,TAU,52),np.linspace(0,84,633))
    r=radius(z);P=np.stack([r*np.sin(a),r*np.cos(a)*1.017,z],-1)
    N=np.stack([np.sin(a),np.cos(a),.0*a],-1)
    m.add(P,N,UNDER,.47,a/TAU,z)
    for start,end,da,dz,steps in [(0,11,30,.231,9),(11,32,26,.265,7),(32,59,22,.269,6),(59,83.93,16,.237,5)]:
        a,z=np.meshgrid(np.arange(da)*TAU/da,np.arange(start,end,dz))
        a=a.ravel()+.5*TAU/da*(np.arange(z.size)//da%2)
        z=z.ravel()+.079*np.cos(2*a)+.053*np.sin(a*3.78+z.ravel()*.781)+rand(-.03,.03,a.shape)
        a+=.062*np.sin(z*.91+1.371*np.cos(a*2))+.026*np.cos(z*2.1+a*5.0)+rand(-.023,.023,a.shape)
        z=np.maximum(.012,z)
        N=np.stack([np.sin(a),np.cos(a),0*a],-1)
        D=np.zeros_like(N);D[:,2]=1
        R=np.cross(N,D)
        q=radius(z);wid=q*(pi/da)*1.18
        C=N*col(q-.014*q);C[:,2]=z
        m.shields(C,N,R,D,wid*rand(.897,1.148,len(z)),dz*rand(1.411,1.868,len(z)),q*.047*rand(.71,1.246,len(z)),m=steps,n=steps,anchor=z[:,None,None],style=1)
    ridges=[];width=[]
    for s in np.arange(.3,61,.254):
        q=radius(s)
        h=rand(.25,.58)*q+np.exp(-s*.11)*.31
        L=rand(.55,1.11)
        ridges.append([[0,q*.945,s],[0,q+.25*h,s+.081],[.067*q,q+h*.81,s+L*.49],[.042*q,q+h,s+L],[0,q+h*1.086,s+1.32*L]])
        width.append(.142*q)
    locks(m,ridges,width,.28,V(1,.13,.05),4,11)
    for s in np.arange(.28,8.75,.195):
        for side in (1,-1):
            q=radius(s)
            m.tube(vec([[.397,.78,s],[.649,1.072,s+.281],[.898,1.32,s+rand(.63,.89)],[.974,1.34,s+1.27]])*V(side*q,q,1),[.101,.091,.058,.001],MANE,7,14,lag=.47)
    # scapula, elbow, bent wrist, palm, four tapering hooked digits, on four limbs
    for s in (10.32,41.7):
        for side in [1,-1]:
            M=V(side,1,1);sg=1 if s<20 else -1;A=V(0,0,s)
            joint=vec([[.41,.073,0],[1.038,-.242,.24*sg],[1.423,-.925,.78*sg],[1.59,-1.315,.61*sg],[1.63,-1.654,-.125*sg],[1.744,-1.972,-.342*sg]])*M+A
            # Draw the forefeet back under the pectoral arch so the
            # toes do not emerge in isolation through the cloud window.
            if s<20:
                joint[:,1]+=.82*smooth(.31,1.84,-joint[:,1])
                joint[:,0]*=1.-.156*smooth(.23,1.13,-joint[:,1])
            m.tube(joint,[.476,.422,.257,.282,.166,.219],SKIN,16,26,anchor=s)
            for i,j in enumerate([1,2,5]):
                m.ellipse(joint[j],[[.441,.401,.468],[.268,.298,.31],[.254,.246,.277]][i],BROW,m=9,n=13,anchor=s)
            for j in range(4):
                f=(j-1.5)*.157
                tip=joint[-1]+V(f*side,-.307,-.255*sg if j else .26*sg)
                m.tube([joint[-1],joint[-1]+V(.6*f*side,-.154,0),tip,tip+V(.016,-.179,.064)],[.131,.116,.082,.054],SKIN,9,10,anchor=s)
                m.tube([tip+V(0,-.119,.023),tip+V(.026,-.245,.056),tip+V(-.003,-.344,.002)],[.079,.054,.002],TOOTH,9,10,anchor=s)
    sprays=[]
    for j in range(16):
        a=j*TAU/16;s=80+rand(-.63,.78)
        sprays.append([[0,0,s],[.13*cos(a),.13*sin(a),s+.88],[.37*cos(a),.37*sin(a),s+1.88],[.44*cos(a),.44*sin(a),s+2.66],[.21*cos(a),.21*sin(a),84.77]])
    locks(m,sprays,.089,.7,V(1,0,0),4,12)
    return m.pack()
