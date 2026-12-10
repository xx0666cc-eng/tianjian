"""Sculpting the skull and mandible as smooth CSG. Functional eyelids, nares and horns."""
from mesh import *
from dermis import field_scales
from anatomy import fit_cranium
from skimage.measure import marching_cubes
from scipy.ndimage import map_coordinates, gaussian_filter
E_RADIUS=.338
A0=V(.319,.04,2.65)
NA=unit(V(.618,.489,.689))
NX,NY,_=frame(NA)
NA_X=unit(.896*NX+.444*NY)
NA_Y=np.cross(NA,NA_X)
def lip(z,x=0):
    return -.452-.122*np.exp(-((z-.77)/.711)**2)+.133*smooth(1.69,2.435,z)-.009*smooth(2.57,2.891,z)+.032*np.exp(-((abs(x)-.226)/.091)**2)*smooth(2.16,2.53,z)
def smin(a,b,k):return np.minimum(a,b)-np.maximum(k-np.abs(a-b),0)**2*(.25/k)
def smax(a,b,k):return -smin(-a,-b,k)
def skull(m,step=.018):
    lo=V(-2.092,-1.56,-1.929)
    hi=V(2.092,1.736,3.184)
    XYZ=[np.arange(a,b,h,dtype='f4') for a,b,h in zip(lo,hi,[step]*3)]
    xx,y,z=np.ix_(*XYZ);x=np.abs(xx)
    def ell(o,r,R=None):
        a,b,c=(x-o[0],y-o[1],z-o[2])
        if R is not None:
            (a,b,c)=[a*i+b*j+c*k for i,j,k in np.asarray(R,dtype='f4').T]
        return (np.sqrt((a/r[0])**2+(b/r[1])**2+(c/r[2])**2)-1)*min(r)
    # Rounded bevels and a flatter cut plane for the dorsal and maxillary bones.
    def block(o,r,power=2.72):
        a,b,c=np.abs(x-o[0])/r[0],np.abs(y-o[1])/r[1],np.abs(z-o[2])/r[2]
        return ((a**power+b**power+c**power)**(1/power)-1.)*min(r)
    u=ell([0,.063,-.23],[1.401,1.121,1.388])
    for o,r,k,ang in [
      ((.96,-.142,-.151),(.654,.72,1.044),.261,(0,-14,0)),
      ((.998,-.199,.437),(.488,.593,.833),.209,(-21,19,0)),
      ((1.126,.219,.592),(.402,.512,.554),.13,(-7,11,5)),
      ((1.342,.283,.612),(.209,.315,.381),.13,(15,3,9)),
      ((.876,.768,.501),(.607,.372,.729),.207,(-4,13,13)),
      ((.861,.71,.86),(.55,.294,.43),.124,(-17,24,16)),
      ((.626,.846,-.395),(.514,.487,.594),.247,(0,0,0)),
      ((0,.475,.746),(.72,.725,1.017),.193,(0,27,0)),
      ((0,.208,1.404),(.507,.482,.969),.157,(0,24,0)),
      ((.565,-.164,1.203),(.361,.411,.919),.154,(-22,7,-18)),
      ((.824,-.088,1.032),(.236,.248,.582),.119,(-42,2,0)),
      ((1.174,-.012,.928),(.582,.161,.377),.092,(29,14,17)),
      ((1.227,-.103,.898),(.662,.108,.244),.064,(34,11,18)),
      ((.905,-.323,.843),(.384,.282,.599),.179,(27,9,8))]:
        u=smin(u,ell(o,r,rot(*ang).astype('f4')),k)
    # Nasal bones taper along the dorsal plane, then swell only around the nares.
    # Lofted sections include the philtrum, soft alar shelf and slight dip of the tip.
    def loft(keys,centers,widths,heights):
        def at(values):return curve(keys,values)(np.clip(z,keys[0],keys[-1])).astype('f4')
        w=np.maximum(.011,at(widths));h=np.maximum(.011,at(heights));v=(y-at(centers))/h
        a=x/(w*(1.-.127*np.clip(v,-1.,1.)))
        q=(np.sqrt(a*a+v*v)-1)*np.minimum(w,h)
        return np.maximum(q,np.maximum(keys[0]-z,z-keys[-1]))
    u=smin(u,loft([.738,1.12,1.58,1.992,2.24,2.502,2.659,2.759,2.825,2.868,2.884],
       [-.01,-.055,-.043,-.087,-.139,-.162,-.161,-.17,-.181,-.193,-.194],
       [.836,.856,.705,.537,.441,.371,.313,.226,.137,.068,.008],
       [.58,.641,.517,.366,.288,.284,.253,.193,.147,.076,.008]),.162)
    u=smin(u,ell([.259,-.05,2.523],[.181,.206,.22],rot(7,-14,8)),.065)
    u=smin(u,ell([.337,-.218,2.341],[.118,.116,.191],rot(13,-11,8)),.034)
    u=smin(u,ell([.184,.214,1.759],[.108,.184,.782],rot(-11,26,0)),.103)
    u=smax(u,-ell([0,-.26,2.911],[.027,.149,.035]),.033)
    # Paired orbital recesses. The cheek and supraorbital ledge are part of the field.
    u=smax(u,-ell(EYE+N*.106-T*.018,[.508,.319,.431],np.stack([T,UP,N],1)),.065)
    for o,r,k,ang in [
        ((.437,.482,1.391),(.553,.149,.217),.098,(37,-6,27)),
        ((.797,.637,1.274),(.608,.171,.265),.085,(38,0,29)),
        ((1.194,.803,1.066),(.568,.169,.237),.074,(32,-7,24)),
        ((1.479,.324,.59),(.175,.203,.206),.101,(41,3,11)),
        ((.386,.864,.887),(.233,.311,.832),.11,(-14,32,9)),
        ((.621,.878,.814),(.265,.272,.814),.128,(-19,26,14)),
        ((.165,.885,.721),(.142,.28,.87),.108,(-8,34,0))]:
        u=smin(u,ell(o,r,rot(*ang).astype('f4')),k)
    # A load-bearing ridge from the nasal root to the temple with a thin
    # swept trailing blade. The orbital overhang is deepest at the inner canthus.
    def arch(points,rs,bevel):
        nonlocal u
        profile=np.interp(x,points[0],points[1]).astype('f4')
        depth=np.interp(x,points[0],points[2]).astype('f4')
        ry=np.interp(x,points[0],rs[0]).astype('f4')
        rz=np.interp(x,points[0],rs[1]).astype('f4')
        dist=(np.sqrt(((z-depth)/rz)**2+((y-profile)/ry)**2)-1)*np.minimum(ry,rz)
        dist=smax(dist,np.maximum(points[0][0]-x,x-points[0][-1]),.068)
        u=smin(u,dist,bevel)
    arch(([.176,.441,.72,.968,1.23,1.46,1.647,1.782,1.871],
          [.428,.485,.585,.676,.817,.929,1.019,1.097,1.146],
          [1.711,1.548,1.427,1.304,1.118,.898,.69,.514,.391]),
         ([.054,.131,.161,.181,.218,.186,.132,.072,.018],
          [.071,.215,.274,.282,.299,.267,.184,.098,.019]),.093)
    arch(([.629,.92,1.104,1.31,1.491,1.662,1.809,1.866],
          [-.202,-.116,-.053,.013,.061,.103,.145,.179],
          [1.34,1.216,1.115,.968,.828,.682,.51,.369]),
         ([.024,.081,.119,.148,.152,.138,.077,.019],
          [.119,.164,.201,.198,.203,.161,.116,.026]),.067)
    # Undercut the malar crest and separate its two planes from the jaw muscle.
    u=smax(u,-ell([1.502,-.269,.934],[.467,.081,.266],rot(31,4,13)),.086)
    u=smin(u,ell([1.072,-.381,.592],[.324,.254,.611],rot(-22,9,-7)),.109)
    u=smin(u,ell([.608,.269,1.409],[.154,.259,.481],rot(-23,34,0)),.096)
    # Masseter joins the arch to the lower rear corner. Smooth scars in the
    # attachment zone keep the trailing edge of the zygoma from undercutting.
    u=smin(u,ell([1.039,-.334,.997],[.285,.289,.574],rot(-18,3,-19)),.102)
    u=smin(u,ell([.802,-.281,1.219],[.242,.294,.537],rot(-23,0,-13)),.126)
    # Continuous sloping upper socket. The gland and lid are tucked beneath this shelf.
    cant=.303
    U=T*np.cos(cant)+UP*np.sin(cant)
    W=UP*np.cos(cant)-T*np.sin(cant)
    u=smin(u,ell(EYE+N*.172+UP*.321+T*.03,[.553,.164,.265],np.stack([U,W,N],1)),.093)
    u=smin(u,ell(EYE+N*.074+UP*.135+T*.37,[.161,.261,.196],np.stack([U,W,N],1)),.08)
    u=smin(u,ell(EYE+N*.144+T*.375+UP*.027,[.142,.283,.214],np.stack([T,UP,N],1)),.084)
    u=smin(u,ell(EYE+N*.268+T*.032+UP*.276,[.555,.18,.218],np.stack([U,W,N],1)),.067)
    # Valley between the raised paired frontal bones.
    u=smax(u,-ell([0,1.321,.919],[.099,.253,.854],rot(0,29,0)),.084)
    u=smax(u,-ell(A0-NA*.049,[.122,.055,.166],np.stack([NA_X,NA_Y,NA],1)),.028)
    u=smax(u,lip(z,x)-y-.016-np.clip((.81-z)*.89,0,1.2),.055)
    jaw=ell([0,-.579,.147],[1.238,.588,1.27])
    for o,r,k,ang in [
      ((.547,-.589,1.069),(.372,.338,.989),.16,(-18,7,0)),
      ((0,-.604,1.16),(.828,.375,1.15),.236,(0,3,0)),
      ((0,-.596,1.634),(.551,.273,.69),.131,(0,2,0)),
      ((.899,-.63,.153),(.577,.436,.782),.191,(0,14,0))]:
        jaw=smin(jaw,ell(o,r,rot(*ang).astype('f4')),k)
    # A single continuous mandible tapers from the masseter into the lip.
    bone=loft([.61,.984,1.38,1.78,2.02,2.29,2.544,2.661,2.751,2.803,2.815],
        [-.614,-.613,-.566,-.512,-.487,-.433,-.393,-.371,-.359,-.346,-.342],
        [1.227,1.032,.824,.633,.49,.397,.329,.271,.213,.091,.012],
        [.489,.416,.327,.267,.209,.165,.143,.119,.104,.042,.012])
    jaw=jaw*(1.-smooth(.684,1.426,z))+bone*smooth(.684,1.426,z)
    jaw=smax(jaw,y-lip(z,x)+.009-np.clip((.776-z)*.64,0,.86),.057)
    i0=int(round(-lo[0]/step))
    for F,mat in [(u,SKIN),(jaw,LOWER)]:
        F+=.0038*np.sin(9*z+11*y)*np.sin(16*xx+5*y)+.0021*np.sin(24*y+2*z)*np.cos(17*z+5*xx)
        F+=(.0021*np.sin(31*xx+3*y)*np.sin(37*y+14*z)+.0017*np.cos(33*z-22*xx+17*y))*smooth(2.77,1.81,z)
        verts,faces,norm,_=marching_cubes(F,0,spacing=(step,)*3,allow_degenerate=False)
        m.add(verts+lo,-norm,mat,faces=faces)
        # field used as a conforming guide for independent scale shells
        grad=np.gradient(F,step)
        def drape(points,axis):
            points=np.array(points)
            index=np.clip(((points-lo)/step).round().astype(int),0,np.array(F.shape)-1)
            if axis==0:
                ix=(F[:,index[:,1],index[:,2]]<0)
            elif axis==1:ix=(F[index[:,0],:,index[:,2]]<0).T
            else:ix=(F[index[:,0],index[:,1],:]<0).T
            where=ix.shape[0]-1-ix[::-1].argmax(0)
            valid=ix.any(0)
            points[:,axis]=lo[axis]+where*step
            p=points[valid]
            coords=((p-lo)/step).T
            g=unit(np.stack([map_coordinates(f,coords,order=1) for f in grad],1))
            p-=g*col(map_coordinates(F,coords,order=1))
            return p,g,valid
        field_scales(m,verts+lo,unit(-norm),F,grad,lo,step,jaw=mat==LOWER)
        if mat==SKIN:
            for s in [-1,1]:
                zz=np.linspace(.54,1.82,69);p0=np.stack([0*zz,lip(zz)+.066,zz],-1)
                p,g,valid=drape(p0,0);p[:,1]=lip(p[:,2],p[:,0])-.007
                p[:,0]=(gaussian_filter(p[:,0],1.42)-.085-.113*smooth(1.28,1.784,p[:,2]))*s
                m.bundle(p,np.linspace(.018,.002,len(p)),CREASE,sides=12,seed=.12,flat=.612)
            m.ellipse([0,-.332,2.328],[.281,.012,.372],CREASE,m=22,n=54,seed=.11)
    del F,u,jaw
def eyes(m):
    for s in [1,-1]:
        M=V(s,1,1)
        m.ellipse(EYE*M,[E_RADIUS]*3,EYEGLASS,m=61,n=96)
        # The two halves meet along the canthi and continue under the brow.
        for upper in [True,False]:
            U=1 if upper else -1
            phi,v=np.meshgrid(np.linspace(-pi/2,pi/2,105),np.linspace(0,1,31))
            a=np.sin(phi)
            bell=np.maximum(0,np.cos(phi))**1.25
            x=(.261+.065*np.maximum(-a,0))*a
            # Outer canthus pulled back. One taut upper crease and a fuller,
            # slightly irregular lower waterline. Opposite sides differ subtly.
            y=.046*a+.017*a*a+.003*bell*sin(1.8*s)+.002*np.sin(phi*5.+s)*bell
            y+=(bell*(.071+.036*a-.013*a*a) if upper else np.maximum(0,np.cos(phi))**.879*(-.089-.03*a-.017*a*a))
            r=np.sqrt(np.maximum(.003,.345**2-x*x-y*y))
            x=x+.136*a*v
            y=y+U*(.39 if upper else .394)*np.cos(phi)*v
            # the orbicularis sweeps over the orbital rim in two soft asymmetric folds
            z=r*(1-v**1.61)-.219*v**2
            z=np.maximum(z,np.sqrt(np.maximum(.00001,.346**2-x*x-y*y))+.001-.008*v**3)-.2*smooth(.772,1.,v)
            z+=.006*np.exp(-v*15)+(.016*np.exp(-((v-.19)/.12)**2)-.009*np.exp(-((v-.37)/.048)**2)+.011*np.exp(-((v-.54)/.165)**2))*bell
            z+=.009*np.sin(pi*v)+.009*np.sin(5*phi+v*15.)*v*bell
            if not upper:
                z+=bell*(.021*np.exp(-((v-.331)/.201)**2)-.074*np.exp(-((v-.637)/.097)**2))
                z+=.008*bell*np.sin(41*a-15.2*v+1.47*np.sin(9*a+v*10.)+sin(s*2.7))*np.sin(pi*v)
                z+=.0037*bell*np.cos(88.*a-26.*v+np.sin(36*a))*np.sin(pi*v)
                medial=smooth(.253,-.531,a)
                z-=.057*smooth(.435,.595,v)*medial*bell
                y+=.061*medial*bell*np.exp(-((v-.414)/.193)**2)
                y-=.036*bell*smooth(.473,.668,v)
                z+=.026*medial*bell*np.exp(-((v-.34)/.082)**2)
                z+=.019*np.exp(-((v-.349+.146*a)/.113)**2)*bell
            z-=.135*smooth(.6,.92,a)*smooth(.19,.97,v)
            P=EYE+col(x)*T+col(y)*UP+col(z)*N
            n=mesh_norm(P)
            n*=np.where((n*N).sum(-1,keepdims=True)<0,-1,1)
            m.add(P*M,n*M,LID,.48,a,v,lag=U*bell*(1-v)**2,detail=U)
            edge=P[0]
            m.bundle(edge*M,.0012+.002*bell[0],CREASE,9,seed=.74,lag=0,detail=U)
            m.v[-1][:,12]=np.repeat(bell[0]*U,10)
            # A meniscus at the wet contact line. The maximum thickness lies
            # towards the lacrimal caruncle, tapering out at both canthi.
            wet=edge+.0033*n[0]-U*.00177*col(bell[0])*UP
            m.bundle(wet*M,.00049+(.00167 if upper else .0024)*bell[0]*(1.-.26*a[0]),24,
                     8,seed=.87 if upper else .47,detail=U)
            m.v[-1][:,12]=np.repeat(bell[0]*U,9)
            # The lower lid is one continuous wrinkled sheet; its exposed
            # edge closes into the shaded pocket under the medial canthus.
            if not upper:
                # Advance the independent random stream for the paired antlers.
                for j in range(3):
                    count=18+2*j
                    for _ in range(5):rng.random(count)
        # Laminar temporal spines continue the paired brow ridges.
        for j in range(4):
            h=.061*sin(j*2.9+s)
            tip=1.958-.084*j+h
            p=[[.936,.716+.039*j,1.181-.078*j],[1.218,.804+.065*j,1.108-.112*j],
               [1.494-.043*j,.924+.076*j,.871-.123*j],[1.691-.04*j,1.045+.071*j,.663-.134*j],
               [tip,1.206+.097*j+h,.309-.167*j]]
            m.tube(vec(p)*M,[.026,.097,.127,.089,.001],BROW,21,34,groove=.022,flat=.39,orient=V(.42*s,.951,.19))
def nostrils(m):
    # The recess is carved out of the head. Its occluded end is behind the alar ridge.
    for s in (1,-1):
        M=V(s,1,1)
        sweep_ellipsoid(m,(A0-NA*.094)*M,.109*NA_X*M,.049*NA_Y*M,.035*NA*M,CREASE,n=45,seed=.21)
def antlers(m):
    for s in [1,-1]:
        M=V(s,1,1)
        branches=[
        ([(.59,.778,-.23),(.7,1.184,-.478),(.838,1.556,-.818),(.975,1.817,-1.306),(1.024,2.062,-1.933),(1.24,2.338,-2.626),(1.402,2.694,-3.038),(1.425,2.926,-3.056)],[.298,.245,.192,.167,.14,.102,.056,.002]),
        ([(.79,1.462,-.736),(.722,1.767,-.716),(.622,2.04,-.553),(.582,2.337,-.451),(.628,2.462,-.478)],[.166,.124,.077,.04,.001]),
        ([(.959,1.81,-1.255),(1.222,1.886,-1.449),(1.485,2.095,-1.662),(1.562,2.36,-1.721)],[.167,.107,.068,.002]),
        ([(1.037,2.047,-1.93),(.935,2.374,-2.077),(.922,2.753,-2.131),(1.006,2.98,-2.074)],[.136,.098,.06,.001]),
        ([(1.136,2.19,-2.438),(1.412,2.239,-2.804),(1.736,2.337,-3.121),(1.82,2.51,-3.22)],[.114,.084,.044,.001])]
        for i,(p,r) in enumerate(branches):
            p=vec(p)*M;p[1:,1]+=rand(-.048,.048,len(p)-1)
            if i>0:
                # Seat forks at the centre of the beam, rounding the hidden base.
                p[0]=vec(branches[0][0][[0,2,3,4,5][i]])*M
                if i==4:p[0]=.62*p[0]+.38*vec(branches[0][0][4])*M
            n=81 if i==0 else 37
            q=resample(p,n);d=np.linspace(0,1,n)
            rr=prof(r,n)*(1+.018*np.sin(d*49)+.013*np.sin(96*d)+.03*np.sin(d*15))
            if i>0:rr[:6]*=[.48,.72,.876,.952,.992,1.]
            m.bundle(q,rr,HORN,40,groove=.037,seed=.28+i*.09)
            if i>0:
                m.ellipse(q[2],vec([.936,.946,1.102])*rr[2],HORN,orient=np.stack(frame(unit(q[3]-q[1])),1),m=15,n=23)
            if i==0:
                for j in range(7):
                    f=3+j
                    m.bundle(q[f:f+3],rr[f:f+3]*[1,1.084,1],RING,30,groove=.04)
        for j in range(2):
            # swept cheek spurs
            m.tube(vec([[1.07,-.014-.221*j,.055-.102*j],[1.553,-.03-.19*j,-.047],[1.712,.033-.167*j,-.242],[1.897-.047*j,.21-.149*j,-.473-.15*j]])*M,[.165,.091,.053,.001],BROW,16,29,groove=.025)
        m.tube(vec([[1.041,.43,-.54],[1.49,.649,-.862],[1.726,.914,-1.286],[1.768,1.123,-1.62]])*M,[.106,.26,.15,.002],EAR,20,23,flat=.41,orient=V(s,0,.6))
def build_head():
    m=Mesh()
    skull(m);eyes(m);nostrils(m);antlers(m)
    return fit_cranium(*m.pack())

