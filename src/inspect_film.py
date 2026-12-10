"""Decoded picture, stream timing, gaze, camera, spine continuity and sound checks."""
from pathlib import Path
import argparse,hashlib,subprocess,json
from fractions import Fraction
import numpy as np
from scipy.signal import butter,sosfilt
from PIL import Image
from motion import action,spine,EYE,NEAR,FOV,HEEL
from breakage import SNAP
def command(args):return subprocess.check_output([str(e) for e in args])
def probe(file):
    return json.loads(command(['ffprobe','-v','error','-show_streams','-show_format','-of','json',file]))
def inspect(file,dest):
    data=probe(file)
    v,a=data['streams'];assert v['codec_name']=='h264' and (int(v['width']),int(v['height']))==(3840,2160)
    assert int(v['nb_frames'])==720 and Fraction(v['avg_frame_rate'])==Fraction(v['r_frame_rate'])==60
    assert a['codec_name']=='aac' and int(a['sample_rate'])==48000 and a['channels']==2
    assert all(abs(float(o['duration'])-12)<.0001 for o in (v,a,data['format']))
    pts=json.loads(command(['ffprobe','-v','error','-select_streams','v:0','-show_packets','-show_entries','packet=pts,duration','-of','json',file]))['packets']
    pts=sorted((int(pk['pts']),int(pk['duration'])) for pk in pts)
    tick=Fraction(v['time_base'])
    assert len(pts)==720 and all(p*tick==Fraction(i,60) and d*tick==Fraction(1,60) for i,(p,d) in enumerate(pts))
    print('PTS strictly regular',len(pts),tick,'seconds per tick,',pts[0][1],'ticks per frame')
    print('file SHA-256',hashlib.sha256(file.read_bytes()).hexdigest())
    base=['ffmpeg','-hide_banner','-loglevel','error','-xerror','-i',file]
    h=command(base+['-an','-f','framemd5','-']).decode()
    hashes=[l.split(',')[-1].strip() for l in h.splitlines() if not l.startswith('#') and l.strip()]
    print('Decoded video frames / distinct MD5',len(hashes),len(set(hashes)))
    assert len(hashes)==len(set(hashes))==720
    dest.mkdir(parents=True,exist_ok=True)
    w,h=192,108
    small=command(base+['-an','-vf','scale=192:108:flags=area','-pix_fmt','rgb24','-f','rawvideo','-'])
    view=np.frombuffer(small,'u1').reshape(720,h,w,3)
    for j in range(12):
        board=view[60*j:60*(j+1)].reshape(6,10,h,w,3).transpose(0,2,1,3,4).reshape(6*h,10*w,3)
        Image.fromarray(board).resize((1440,486),Image.Resampling.LANCZOS).save(dest/('review_%02d.jpg'%j),quality=91,subsampling=0)
    rgb=view.astype('f4')
    dif=np.mean(abs(np.diff(rgb,axis=0)),axis=(1,2,3))
    print('Mean RGB change per frame at 192x108: min median p99 max',np.percentile(dif,[0,50,99,100]),'max at',np.argmax(dif)+1)
    print('worst per-channel clipping fraction',np.max(np.mean(rgb>253,axis=(1,2,3))))
    eye=[];error=[];neck=[];locations=[];sp=[];pose=[];nose=[]
    tan=np.tan(np.deg2rad(FOV*.5))
    def project(a,p):
        x,y,z=a['cam'].T@(p-a['camPos'])
        return np.array([1920.-1080.*x/(z*tan),1080.+1080.*y/(z*tan)])
    for i in range(720):
        t=i/60;a=action(t)
        centres=[];offsets=[]
        for local,direction in [(NEAR,'lookNear'),(EYE,'look')]:
            q=a['H']+a['B']@local
            centres.append(project(a,q))
            call=a['camPos']-q
            offsets.append(np.rad2deg(np.arccos(np.clip(np.dot(a['B']@a[direction],call)/np.linalg.norm(call),-1,1))))
        eye.append(centres);error.append(offsets)
        pose.append(np.rad2deg(np.arctan2(a['B'][0,2],a['B'][2,2])))
        nose.append(project(a,a['breath']))
        c,x,y,z=spine(t)
        sp.append(np.max(np.linalg.norm(np.diff(c,axis=0),axis=-1)))
        neck.append(np.max(np.linalg.norm(np.diff(z,axis=0),axis=-1))/.08309)
        locations.append(a['camPos'])
    E=np.array(eye);error=np.array(error);C=np.array(locations);nose=np.array(nose)
    print('Head yaw in degrees at 0, 3.5, 5, 7, 8.5, 10, last:',np.round(np.array(pose)[[0,210,300,420,510,600,719]],2))
    print('Gaze-axis error after 2.4s / final 3s, near and far (degrees)',error[144:].max(0),error[540:].max(0))
    assert error[540:].max()<1
    print('Left and right eye centre bounds final 3s (px)',E[540:].min(0),E[540:].max(0))
    print('Eye centre excursion final 2s, x and y (px)',np.ptp(E[600:],axis=0))
    previous=action(719/60.,settle=False)
    old_eyes=np.array([project(previous,previous['H']+previous['B']@p) for p in (NEAR,EYE)])
    old_nose=project(previous,previous['breath'])
    prior_yaw=np.rad2deg(np.arctan2(previous['B'][0,2],previous['B'][2,2]))
    print('Without/with forward settle, yaw in degrees at frame 719',round(prior_yaw,3),round(pose[-1],3))
    sep=nose[:,0]-E[:,:,0].mean(1)
    print('Projected horizontal snout offset from eye midpoint, px at 719',round(old_nose[0]-old_eyes[:,0].mean(),2),round(sep[-1],2))
    print('Peak projected eye height difference, 9.6 to end',np.max(abs(E[576:,0,1]-E[576:,1,1])))
    assert abs(pose[-1])<8. and abs(sep[-1])<420.
    print('Frame changes before / across / after each encoding boundary',np.round([dif[j-2:j+1] for j in range(120,720,120)],3))
    print('Minimum vertical separation, eyes to nostril midpoint (px)',(nose[540:,1]-E[540:,:,1].max(1)).min())
    print('Largest spine interval (m) and centreline curvature (/m)',max(sp),max(neck))
    print('Camera displacement (m) 7.00 to 9.20',C[552]-C[420])
    print('Lowest position (s, m)',C[:,1].argmin()/60.,C[:,1].min(),'heel event',HEEL)
    print('Parallax at sample world positions, rotation held fixed at 9.2s')
    a=action(9.2);b=a.copy();b['camPos']=C[420]
    for p in [[1.01,-.533,-2.03],[-1.8,.07,-3.12],[-20,4,-52]]:
        print(p,np.round(project(a,p)-project(b,p),2))
    def amber(i,k):
        x,y=np.round(E[i,k]/20).astype(int)
        # Approximate region at 1:20 scale. Count amber only, not dark pupils.
        rr,g,b=rgb[i,max(0,y-8):max(0,y+9),max(0,x-13):max(0,x+14)].transpose(2,0,1)
        return int(((rr>78)&(rr>1.29*g)&(g>1.32*b)&(g>32)).sum())
    A=np.array([[amber(i,j) for j in [0,1]] for i in range(720)])
    print('Decoded amber counts (both projected regions), min and max over last 3s',A[540:].min(0),A[540:].max(0))
    # The pupil splits the iris. Measure both amber crescents at native
    # resolution as well as the single largest continuous patch. The regions
    # are specific to the locked shot from 9 s onwards.
    from scipy.ndimage import label
    cuts=[50,90,110,142,252,308,419,444,460,473,494,499,500,501,511,524,540,554,568,576,594,620,641,678,719]
    belt=Image.new('RGB',(1600,900))
    frame_ids=sorted(set(cuts)|set(range(540,720)))
    def gaze_frames():
        # Decode the requested frames without interpolation or timing conversion.
        choose='+'.join('eq(n\\,%s)'%i for i in cuts if i<540)+'+gte(n\\,540)'
        cmd=['ffmpeg','-v','error','-xerror','-i',str(file),'-an','-vf','select='+choose,
             '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-']
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE)
        count=3840*2160*3
        try:
            for i in frame_ids:
                raw=p.stdout.read(count)
                if len(raw)!=count:raise ValueError('Short read at frame '+str(i))
                yield i,np.frombuffer(raw,'u1').reshape(2160,3840,3)
            assert not p.stdout.read(1) and p.wait()==0
        finally:
            p.stdout.close()
            p.wait()
    iris=[];local=[];prev=None;fog=[]
    for i,frame in gaze_frames():
        if i in cuts:
            # Keep the projected near eye centred, only on this diagnostic sheet.
            j=cuts.index(i);a=action(i/60)
            dep=-(a['cam'].T@(a['H']+a['B']@NEAR-a['camPos']))[2]
            dx=round(1.74*1080*.338/(tan*dep));dy=round(dx*9/16)
            x,y=np.rint(E[i,0]).astype(int)
            tile=Image.fromarray(frame[y-dy:y+dy,x-dx:x+dx]).resize((320,180),Image.Resampling.LANCZOS)
            belt.paste(tile,((j%5)*320,(j//5)*180))
        if i<540:continue
        fog.append([frame[892:1370,1352:1974,1].mean(),frame[916:1368,2398:3004,1].mean()])
        metrics=[]
        for x0,x1,y0,y1 in [(782,1332,426,752),(2320,2812,432,750)]:
            crop=frame[y0:y1,x0:x1].astype('f4')
            r,g,b=crop.transpose(2,0,1)
            mask=(r>79)&(r>1.30*g)&(g>1.32*b)&(g>32)
            comp,npatch=label(mask,np.ones((3,3),dtype='u1'))
            sizes=np.bincount(comp.ravel(),minlength=2)[1:]
            y,x=np.nonzero(mask)
            metrics.append([mask.sum(),sizes.max(),x.mean()+x0 if x.size else np.nan,
                            y.mean()+y0 if y.size else np.nan])
        iris.append(metrics)
        blocks=[frame[284:536,1554:2264,1],frame[542:916,810:2920,1],frame[820:1444,1480:2380,1],
                frame[120:606,3040:3756,1],frame[1274:2082,2904:3796,1]]
        now=[z.astype('f4') for z in blocks]
        if prev is not None:
            local.append([(np.abs(u-v).mean(),abs(u.mean()-v.mean())) for u,v in zip(now,prev)])
        prev=now
    belt.save(dest/'eyeline.jpg',quality=96,subsampling=0)
    print('Eyeline contact sheet frame numbers',cuts)
    clouds=np.asarray(fog)
    print('Mean decoded green next to each nostril before / during / after, 9–9.5, 10.4–10.9, 11.8–12')
    for seg in [clouds[:30],clouds[84:114],clouds[168:]]:
        print(seg.mean(0).round(2))
    Q=np.asarray(iris)
    print('Native-resolution frames with both irises detected:',int(np.sum((Q[:,:,0]>0).all(1))),'of 180')
    assert np.all(Q[:,:,0]>0)
    print('Native iris area, largest patch and xy centroid, rows near/far, minimum then maximum')
    print(np.round(np.nanmin(Q,axis=0),2));print(np.round(np.nanmax(Q,axis=0),2))
    print('Largest iris centroid step in pixels',np.nanmax(np.linalg.norm(np.diff(Q[:,:,2:4],axis=0),axis=2),axis=0))
    print('Peak green MAD and absolute mean change, forehead / eyes / nose / side hair and sky / rock')
    print(np.max(local,axis=0).round(3))
    print('Mean frame difference quantiles, settled gaze',np.percentile(dif[557:],[0,50,95,100]))
    for i in [0,30,45,60,90,120,150,205,255,300,330,400,450,473,540,600,675,719]:
        print(i,'near eye px',np.round(E[i,0]).astype(int),'amber pixels L/R',A[i])
    wav=command(base+['-vn','-f','f32le','-ac','2','-ar','48000','-'])
    snd=np.frombuffer(wav,'<f4').reshape(-1,2)[:576000].astype('f8')
    assert len(snd)==576000 and np.isfinite(snd).all()
    print('Decoded audio peak dBFS',20*np.log10(abs(snd).max()),'L/R correlation',np.corrcoef(snd.T)[0,1])
    for f1,f2 in [(30,170),(640,1700),(2400,8200)]:
        x=sosfilt(butter(3,[f1,f2],btype='bandpass',fs=48000,output='sos'),snd,axis=0)
        db=10*np.log10(1.e-12+np.mean(x.reshape(600,-1,2)**2,axis=1))
        print(f1,f2,'Hz: max 20ms bin (s)',np.argmax(db.mean(-1))*.02,'mean L/R by cue')
        for a,b in [(0,3.5),(7.19,8.39),(8.68,9.61),(9.65,11.93)]:
            print(a,b,np.round(db[round(a*50):round(b*50)].mean(0),1),end=' / ')
        print()
        level=np.mean(x.reshape(1200,-1,2)**2,axis=(1,2))
        start,stop=(965,1192) if f1<100 else (777,820)
        p=(start+np.argmax(level[start:stop])+.5)*.01
        print('Loudest local 10ms bin centre (s)',round(p,4),'for',start/100,stop/100)
        if f1==2400:
            print('Offset from lowest footfall pose (ms)',round(1000.*(p-HEEL),1))
            k=754+np.argmax(level[754:764]);q=(k+.5)*.01
            db=10.*np.log10(1.e-12+np.mean(x[480*k:480*(k+1)]**2,axis=0))
            print('Pine fracture 10ms peak centre / delta from break (ms) / L,R dBFS',q,round(1000*(q-SNAP),2),db.round(3))
            assert abs(q-SNAP)<.035 and db[0]>db[1] and abs(p-HEEL)<.06
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('file',type=Path);p.add_argument('--dest',type=Path,default=Path('work/review'))
    inspect(**vars(p.parse_args()))
