"""A stereophonic sound stage, synthesized from turbulence, resonances and point impacts."""
from pathlib import Path
import argparse,math
import numpy as np
from scipy.signal import butter,sosfilt,fftconvolve
from scipy.io import wavfile
from scipy.interpolate import CubicSpline
from motion import action,smooth,HEEL
fs=48000
dur=12
count=dur*fs
t=np.arange(count)/fs
rng=np.random.default_rng(616555)
def norm(x):return x/(np.sqrt(np.mean(x*x))+1.e-14)
def band(x,l,h,order=2):
    return sosfilt(butter(order,[l,h],btype='bandpass',fs=fs,output='sos'),x,axis=0)
def noise(l,h,n=count):return norm(band(rng.standard_normal(n),l,h,3))
def mod(hz,amount):
    n=int(hz*dur)+4
    x=CubicSpline(np.linspace(-.5,12.5,n),rng.normal(size=n))(t)
    return np.clip(1+amount*x,.12,1+2.23*amount)
def bell(c,r):return np.exp(-((t-c)/r)**2)
def stereo():return np.zeros((count,2))
def pan(bus,x,side,gain=1.,time=0.):
    start=int(round(fs*time))
    first=max(0,-start);last=min(len(x),count-start)
    a=np.asarray(side)
    for ch,s in enumerate([-1,1]):
        da=int(24*max(0,-s*float(a.mean())))
        i=first;j=min(last,count-start-da)
        if j<=i:continue
        g=np.sqrt(.5+.5*s*a)
        xx=x[i:j]*(g if g.ndim==0 else g[i:j])*gain
        bus[start+da+i:start+da+j,ch]+=xx
def foley():
    land=stereo()
    # shoe sole scuffs, the heel bites and weight settles
    for c,r,A,side in [(7.349,.071,.36,-.19),(7.493,.108,.54,-.1),(HEEL-.019,.04,.94,-.16),(HEEL+.043,.059,.79,-.12),(HEEL+.213,.063,.41,-.05)]:
        n=int(r*fs*6)
        a=np.arange(n)/fs-2.6*r
        phase=np.exp(-np.abs(a/r)**1.54)
        flicker=.72+.29*noise(12,73,n)
        grain=.107*noise(460,1780,n)+.054*noise(2590,6370,n)+.081*noise(146,613,n)
        pan(land,phase*flicker*grain,side,A,c-2.6*r)
    for c,amp in [(7.467,.25),(HEEL-.012,1.),(HEEL+.058,.46),(HEEL+.224,.16)]:
        n=int(.25*fs);u=np.arange(n)/fs
        h=np.exp(-u*22.)*(1-np.exp(-u*320.))
        x=(noise(49,121,n)*.246+noise(128,288,n)*.091)*h
        pan(land,x,-.124,amp,c)
    def pebble(when,pan0,a,f,bounce):
        for k in range(bounce):
            length=rng.uniform(.018,.063);n=int(length*fs)
            u=np.arange(n)/fs
            tau=rng.uniform(.0023,.0085)
            shell=np.exp(-u/tau)*(1-np.exp(-u/.000239))
            x=.32*noise(770,7700,n)
            for v,b in [(1.,.59),(1.619,.3),(2.542,.147),(3.81,.07)]:
                x+=b*np.sin(2*np.pi*v*f*u+rng.uniform(0,3.14))*np.exp(-u*v/(2*tau))
            pan(land,x*shell,pan0,a,when)
            when+=rng.uniform(.019,.098)*(.68**k)
            a*=.64
    for c,n,r,A in [(7.347,17,.057,.549),(7.503,31,.089,.577),(HEEL+.013,74,.047,.94),(HEEL+.194,23,.071,.535),(HEEL+.405,9,.072,.28)]:
        for _ in range(n):
            pebble(rng.normal(c,r),rng.uniform(-.53,.28),A*rng.uniform(.031,.188),rng.uniform(720,2970),rng.integers(1,4))
    for f,at in [(1340,8.087),(1717,8.235),(1003,8.368)]:
        pebble(at,-.37,rng.uniform(.087,.143),f,4)
    return land
def wind():
    air=stereo()
    valley=mod(.71,.151)*(.88+.19*bell(3.1,1.44)-.24*bell(9.3,1.3))
    shared=noise(43,149)*.030+noise(167,411)*.015+noise(340,1690)*.009
    for ch in range(2):
        cloud=.023*noise(74,274)+.016*noise(250,839)+.0069*noise(710,2270)
        air[:,ch]+=valley*(cloud*mod(1.14,.136)+shared)
    # narrow layers of needles and larger, slower mountain eddies
    gust=(.54+.66*bell(.82,.842)+.89*bell(3.98,1.2)+.32*bell(6.61,.717)+.48*bell(7.38,.321)+.26*bell(11.27,.811))*mod(1.53,.157)
    for j,(lo,hi,db) in enumerate([(218,510,.014),(544,1381,.016),(1250,4240,.0108),(3400,8480,.0041),(7410,12780,.0015)]):
        x=noise(lo,hi)*gust*mod(4.1+j,.207)*mod(34.,.069)
        pan(air,x,-.747+.067*j,db)
    # branches brush each other above and to the left
    for sec in [.412,1.443,3.17,3.675,4.29,6.14,7.365,10.944]:
        x=(noise(1644,4920)*.005+noise(5100,10620)*.0042)*bell(sec,rng.uniform(.045,.159))*mod(43,.22)
        pan(air,x,-.763)
    return air
def animal():
    d=stereo()
    knots=np.linspace(0,dur,361)
    # Preserve the original audio perspective, including the final breath.
    cams=[action(q,settle=False) for q in knots]
    P=np.array([a['cam'].T@(a['breath']-a['camPos']) for a in cams])
    distance=np.interp(t,knots,np.linalg.norm(P,axis=1))
    # Passing air comes from the skull, then the two nares take over at close range.
    K=np.array([a['cam'].T@(a['H']-a['camPos']) for a in cams])
    route=np.interp(t,knots,np.clip(K[:,0]/-K[:,2]*1.36,-.81,.81))
    nostril=np.interp(t,knots,np.clip(P[:,0]/-P[:,2]*1.12,-.72,.72))
    side=route*(1.-smooth(4.4,8.13,t))+nostril*smooth(4.4,8.13,t)
    near=(2.6/(distance+.48))**1.15
    # air displaced by the passing head, followed by a quieter pressure change at the turn
    drift=(bell(1.423,1.26)*.72+bell(4.08,.984)*.48+bell(7.146,.734)*.94)
    pan(d,(.059*noise(29,77)+.028*noise(95,267)+.014*noise(220,604))*mod(1.42,.178)*drift,route*.91)
    quiet=bell(1.03,.87)*.61+bell(4.08,1.056)*.46+bell(7.24,.961)*.813+bell(8.34,.531)*.334
    intake=.054*noise(72,136)+.038*noise(181,373)+.047*noise(351,892)+.019*noise(924,2666)+.007*noise(2120,4620)
    pan(d,intake*quiet*near*mod(4.22,.138),side)
    # warm pressure release through two slightly offset nasal passages
    release=np.interp(t,knots,[a['air'] for a in cams])
    plume=release*(.776+.141*bell(10.464,.355)+.062*bell(11.286,.226))
    turbulence=mod(5.2,.115)*mod(15.89,.069)*mod(1.49,.075)
    common=noise(38,82)*.111+noise(82,154)*.106+noise(193,345)*.066
    for j in range(2):
        rasp=noise(103,216)*.069+noise(248,604)*.068+noise(611,1369)*.03+noise(1502,4710)*.012
        jet=(.56*common+rasp*.69)*turbulence
        jet+=noise(53,105)*.036*mod(3.86,.207)
        jet+=noise(1231,3522)*.019*bell(10.211,.543)
        jet+=noise(281,467)*.025*bell(10.83,.647)
        pan(d,jet*plume*near,side*.82-.17+j*.34,.947,j*.026)
    # very low irregular throat resonance, kept unvoiced
    pan(d,noise(31,58)*.063*mod(7.1,.108)*plume,side*.47)
    return d
def reflect(x):
    out=stereo()
    for k in range(2):
        impulse=np.zeros(int(fs*1.28))
        for tau,m in [(0.027,.071),(.055,.059),(.117,.047),(.198,.028),(.289,.019),(.575,.014)]:
            idx=int(fs*(tau+rng.uniform(-.006,.006)))
            impulse[idx]=m
        ts=np.arange(len(impulse))/fs
        diffuse=band(rng.standard_normal(len(impulse)),123,3260)
        diffuse*=np.exp(-5.1*ts)*smooth(.04,.165,ts)
        impulse+=diffuse/np.linalg.norm(diffuse)*.091
        out[:,k]=fftconvolve(x[:,1-k]*.63+x[:,k]*.37,impulse)[:count]
    return band(out,74,3280)
def fracture():
    """Shearing fibres on the observer's left, then the moving crown."""
    from breakage import BRUSH,TOUCH,SNAP
    bus=stereo()
    # Source is a few metres away. Leave a short propagation delay.
    arrival=SNAP+.009
    load=bell(TOUCH+.118,.092)
    grain=mod(29.,.22)*mod(8.9,.15)
    drag=(.012*noise(773,2580)+.006*noise(3140,9520))*grain
    pan(bus,drag*(bell(BRUSH+.056,.054)+load*.91),-.66)
    pan(bus,load*grain*(.019*noise(196,407)+.008*noise(492,930)),-.65)
    # Each release has a slightly different pitch and damping. No tonal tail.
    for dt,amp,decay,tune in [(-.107,.14,.009,1.41),(-.046,.227,.013,1.23),
            (-.012,.37,.007,1.38),(0.,1.,.021,1.),(.006,.56,.014,.79),
            (.019,.48,.01,1.115),(.036,.305,.016,1.22),(.073,.18,.013,.96)]:
        u=np.arange(round(fs*decay*7.))/fs
        env=(1.-np.exp(-u/.00048))*np.exp(-u/decay)
        attack=.097*noise(306,1275,len(u))+.088*noise(1650,4840,len(u))
        attack+=.036*noise(3080,8360,len(u))
        wave=attack*np.exp(-.48*u/decay)
        for h,b,loss in [(253,.071,.29),(426,.133,.43),(768,.058,.76),(1313,.047,1.18)]:
            wave+=b*np.sin(2.*np.pi*h*tune*u*(1.+.036*np.exp(-137.*u))+rng.uniform(0.,3.14))*np.exp(-loss*u/decay)
        pan(bus,env*wave,-.677+.53*dt,amp,arrival+dt)
    rush=bell(SNAP+.164,.127)+.59*bell(SNAP+.312,.085)
    sweep=(.017*noise(180,630)+.012*noise(841,2394)+.006*noise(3580,9140))*mod(19.,.233)
    pan(bus,sweep*rush,-.63+.24*smooth(SNAP,SNAP+.452,t))
    return bus

def make(file):
    base=wind();foot=foley();breath=animal()
    wood=fracture()
    direct=.807*base+.756*foot+breath+wood
    x=direct+reflect(foot*.745+breath+base*.426+wood*.73)
    x=band(x,28,15150)
    x*=(smooth(0,.057,t)*(1.-smooth(11.888,11.999,t)))[:,None]
    # Peak margin remains available for AAC reconstruction
    x*=.748/np.max(np.abs(x))
    limit=np.tanh(1.06*x)/1.06
    file.parent.mkdir(exist_ok=True,parents=True)
    wavfile.write(file,fs,limit.astype('f4'))
    print('stereo samples',len(x),'sample peak dBFS',20*np.log10(abs(limit).max()))
    for a,b in [(0,3),(3,5.5),(5.5,7.19),(7.19,8.4),(8.5,9.6),(9.64,11.92)]:
        s=limit[int(fs*a):int(fs*b)]
        print(a,b,'RMS L/R dBFS',np.round(10*np.log10(np.mean(s*s,axis=0)),2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('target',type=Path)
    make(p.parse_args().target)

