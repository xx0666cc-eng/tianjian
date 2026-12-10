"""Tianjian / the camera and the spine, metres and seconds. +Y is up."""
import numpy as np
from scipy.interpolate import CubicSpline
from math import sin,cos,pi
V=lambda *p:np.array(p,float)
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def smooth(a,b,t):
    u=np.clip((t-a)/(b-a),0.,1.)
    return u*u*(3-2*u)
def ease(a,b,t):
    u=np.clip((t-a)/(b-a),0.,1.)
    return u*u*u*(10+u*(6*u-15))
def rot(y=0,x=0,z=0):
    q,p,r=np.radians([y,x,z])
    return np.array([[cos(q),0,sin(q)],[0,1,0],[-sin(q),0,cos(q)]])@np.array([[1,0,0],[0,cos(p),-sin(p)],[0,sin(p),cos(p)]])@np.array([[cos(r),-sin(r),0],[sin(r),cos(r),0],[0,0,1]])
def curve(ts,pts):
    return CubicSpline(ts,pts,bc_type='natural')
# The observer is at y=0. The original ledge is at about y=-1.48.
# Motion is authored in world coordinates, separately from the view.
walk=curve([-1,0,.9,1.7,2.7,3.55,4.24,5.16,5.93,6.49,7.03,7.42,7.88,8.48,8.93,9.55,10.6,12.,12.8],
    [[-9.54,-3.53,-10.9],[-7.72,-2.947,-10.56],[-5.736,-2.018,-10.28],[-3.868,-1.01,-10.08],[-2.136,-.26,-9.98],[-1.487,-.05,-9.915],[-1.406,.017,-9.693],[-1.458,.032,-9.22],[-1.298,.076,-8.686],[-1.031,.137,-7.65],[-.819,.232,-6.19],[-.583,.311,-5.18],[-.431,.318,-4.59],[-.436,.285,-4.402],[-.475,.259,-4.379],[-.481,.255,-4.393],[-.488,.234,-4.398],[-.482,.241,-4.404],[-.474,.249,-4.41]])
turn=curve([-1,0,1.6,2.65,3.32,4.14,5.,5.83,6.52,7.13,7.69,8.13,8.66,9.26,10.53,12.,12.8],
   [[89.,-3.6,.23],[93.,-2.1,.39],[90.,-.6,.18],[80.,1.9,-.68],[73.4,3.17,-.96],[59.,4.2,-.25],[40.2,4.8,.86],[31.3,5.37,1.04],[21.5,6.,.42],[12.6,6.52,-.62],[10.83,6.68,-1.13],[9.5,6.26,-1.14],[7.51,6.084,-.91],[7.17,5.89,-.73],[7.11,6.07,-.68],[7.27,5.94,-.62],[7.34,5.91,-.59]])
# A local retake after the falling bough and heel strike. Keep the
# original motion available for the unaltered stereo mix.
START_FRAME=500
SETTLED=9.59
def closing(t):
    return ease(START_FRAME/60.,SETTLED,t)
def head(t,settle=True):
    # Retain observer, eye cue and braking beats. Bring the passing skull
    # in from the same left-hand bearing, with a little more flank visible.
    p=walk(t)+V(.105*ease(5.97,8.34,t)+.004*sin(1.41*t),.005*sin(1.88*t),.004*sin(1.37*t))
    q=turn(t)-V(1.58*ease(5.97,8.34,t),0,0)
    tidal=1.-ease(4.83,8.34,t)
    q=q+V(5.33*ease(4.0,8.28,t),1.23*(1.-smooth(3.8,7.7,t)),0.)
    p=p+V(-.138,.076,.043)*(1.-tidal)
    # The added clearance to the far bend is taken up continuously by the spline.
    p=p-.266*tidal*(p+rot(*q)@V(-1.138,.341,.944))
    # Follow the same left-to-right bearing. The long snout passes below
    # the brow, and the final three-quarter relief leaves both eyes readable.
    late=ease(4.5,8.33,t)
    R=rot(5.25*ease(2.6,5.03,t)+.91*late,0,0)@rot(*q)@rot(0,
        7.2*(1.-smooth(2.81,6.92,t))+.91*late,3.86*late)
    p+=V(-.165,.172,-.026)*late
    p+=V(0,.076,0)*(1.-smooth(3.39,5.82,t))
    p-=.087*(1.-ease(4.21,7.04,t))*(p+R@V(-1.138,.341,.944))
    p[1]+=.421*smooth(1.45,3.94,t)*(1.-smooth(5.47,7.16,t))
    if settle and t>START_FRAME/60.:
        # Reorient about a point just forward of the eyes. This keeps the
        # face in frame while the snout swings in and the nape follows it.
        u=closing(t)
        S=rot(-10.43*u)@R@rot(0.,-.17*u,-2.13*u)
        p=p+(R-S)@V(0.,.137,1.539)
        R=S
    return p,R
EYE=V(1.138,.341,.944)
MIRROR=V(-1,1,1)
NEAR=EYE*MIRROR
N=unit(V(.523,-.041,.851))
UP=unit(V(0,1,0)-N*N[1])
T=np.cross(UP,N)
NOSE=V(.241,-.0609,3.39209)
NOST=unit(V(.704,.515,.494))
FOV=45.5
HEEL=7.875
def pulse(t,c,w):return np.exp(-((t-c)/w)**2)
def observer(t):
    # One retreat, heel strike, opposite rock and a damped return. No sustained jitter.
    back=ease(7.19,7.95,t); release=smooth(7.92,8.63,t)
    start=pulse(t,7.43,.153); fall=pulse(t,HEEL,.101)
    recoil=pulse(t,8.104,.133); after=pulse(t,8.34,.157)
    ring=pulse(t,8.609,.187); settle=pulse(t,8.91,.227)
    wind=pulse(t,7.196,.28)
    pos=V(.012*sin(1.1*t)-.208*back-.051*fall+.029*recoil+.026*release-.012*after,
          .008*sin(1.73*t)+.023*start-.052*back-.139*fall+.061*recoil-.036*after+.019*ring-.007*settle+.018*release,
          .009*cos(1.28*t)+.607*back+.032*wind+.046*fall-.049*release-.019*recoil+.009*after)
    pitch=-10.45+9.61*smooth(.43,3.63,t)+.6*smooth(4.73,6.85,t)+.72*wind+.8*start-2.21*fall+1.372*recoil-.817*after+.359*ring-.133*settle-.27*release
    yaw=6.65-7.29*ease(.28,3.83,t)+1.35*ease(3.71,6.51,t)-.536*back+.41*start-.917*fall+.497*recoil-.181*after+.066*ring
    roll=.13*sin(t*1.22)+.43*wind+1.34*start-1.78*fall+1.016*recoil-.529*after+.242*ring-.089*settle
    return pos,rot(yaw+.038*sin(t*1.87),pitch+.056*sin(t*1.58),roll)
def action(t,settle=True):
    eye,camera=observer(t)
    origin,basis=head(t,settle=settle)
    fix=.89*smooth(1.48,1.993,t)+.11*smooth(2.02,2.38,t)
    target=basis.T@(eye-origin)
    def gaze(side):
        f=unit(target-side*EYE)
        lead=unit((N-.29*T+.01*UP)*side)
        # Each globe converges independently on the observer, with small fixation corrections.
        # Brief settling movements after acquisition, then tiny corrections
        # during the retreat. Both eyes share the same point of attention.
        def catch(start,hold,fall):
            return smooth(start,start+.068,t)*(1.-smooth(start+hold,start+fall,t))
        h=.014*catch(1.89,.104,.266)-.009*catch(2.412,.17,.45)
        h+=.0093*catch(4.887,.185,.394)-.0077*catch(6.92,.162,.432)
        h+=.0082*catch(7.405,.105,.243)-.0068*catch(8.082,.168,.334)
        h+=.0061*catch(9.318,.143,.318)-.0048*catch(10.927,.246,.537)
        v=-.009*catch(1.946,.166,.362)+.0048*catch(7.886,.131,.291)+.0049*catch(10.313,.131,.372)
        return unit((1.-fix)*lead+fix*f+UP*(v+.0024*sin(3.65*t))+T*(h+.0021*sin(4.5*t)))
    air=smooth(9.65,10.32,t)*(1.-smooth(10.62,11.912,t))
    lid=.113*(smooth(1.91,2.53,t)-smooth(2.91,4.62,t))+.053*pulse(t,7.61,.39)+.059*pulse(t,10.43,.594)
    lid+=.171*pulse(t,2.134,.123)+.112*pulse(t,4.196,.158)+.148*pulse(t,7.566,.101)+.051*pulse(t,10.361,.173)
    follow=turn(t-.31)[0]-turn(t)[0]
    if settle and t>START_FRAME/60.:
        follow+=10.43*(closing(t)-closing(t-.31))
    return dict(camPos=eye,cam=camera,H=origin,B=basis,look=gaze(V(1,1,1)),lookNear=gaze(MIRROR),lid=lid,air=air,t=t,
                breath=origin+basis@(NOSE*V(0,1,1)),flow=basis@NOST,flank=follow,
                surge=walk(t)[2]-walk(t-.31)[2],brake=walk(t+.156)[2]+walk(t-.156)[2]-2.*walk(t)[2])
def spine(t):
    p,b=head(t)
    bend=ease(2.35,5.64,t); tow=ease(5.32,8.9,t)
    # The neck pulls the crest off to the left, then the long back dips below the fog.
    k=np.array([p+b@V(0,-.066,-.32),p+b@V(0,-.136,-1.776),
        walk(t-.182)+rot(turn(t-.346)[0]-3.61,turn(t-.174)[1],0)@V(0,-.386,-3.425),
        [-13.83+5.23*smooth(-.03,3.9,t)+2.74*bend+3.38*tow,-2.41+1.86*bend+.137*tow,-12.25-.67*bend+2.11*tow],
        [-14.47+3.87*bend+3.59*tow,-4.38-.89*bend,-16.38],
        [-10.17+1.57*bend+1.31*tow,-6.65,-21.2],[-4.41+.273*t,-6.41-1.28*sin(.47*t),-24.9],
        [2.81+.168*t,-6.14+.48*sin(.57*t-2.9),-27.25],[8.88+.231*t,-7.04,-31.63],
        [10.51,-9.2,-39.63],[4.17,-8.26,-45.9],[-8.26,-7.3,-51.87],[-16.42,-7.42,-57.88],[-21.74,-8.97,-66.33],[-15.22,-8.71,-76.36],[-4.13,-7.17,-82.9]])
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(k,axis=0),axis=1))]
    q=curve(d,k)(np.linspace(0,d[-1],1401))
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    s=np.linspace(0,85,1024)
    c=np.stack([np.interp(s,arc,a) for a in q.T],-1)
    z=-unit(np.gradient(c,axis=0)); x=unit(np.cross([0,1,0],z)); y=np.cross(z,x)
    roll=(np.deg2rad(turn(t)[2])*np.exp(-s/3.0)+.11*np.sin(s*.48-t*.94)*smooth(0,3,s))[:,None]
    a,b=x*np.cos(roll)+y*np.sin(roll),y*np.cos(roll)-x*np.sin(roll)
    return np.ascontiguousarray([c,a,b,z],np.float32)
