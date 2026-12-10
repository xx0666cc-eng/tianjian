"""Native 3840 x 2160 production runner for the continuous 60 Hz shot."""
from pathlib import Path
import hashlib,subprocess,sys,argparse,json
from fractions import Fraction
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'src'
W,H,RATE,COUNT=3840,2160,60,720
STEP=120
def call(*cmd):
    subprocess.run([str(i) for i in cmd],check=True)
def task(name,*args):
    call(sys.executable,'-B',SRC/name,*args)
def info(f):
    return json.loads(subprocess.check_output(['ffprobe','-v','error','-show_data_hash','sha256',
        '-show_entries','stream=codec_name,nb_frames,width,height,avg_frame_rate,extradata_hash,sample_rate,channels,duration','-of','json',str(f)]))['streams']
def chunks(folder):
    return [folder/f'frames_{i:03d}_{i+STEP-1:03d}.mp4' for i in range(0,COUNT,STEP)]
def partcheck(f):
    v=info(f)[0]
    if not (v['codec_name']=='h264' and (v['width'],v['height'])==(W,H) and
            int(v['nb_frames'])==STEP and Fraction(v['avg_frame_rate'])==RATE and float(v['duration'])==STEP/RATE):
        raise ValueError('Incomplete 4K render group: '+str(f))
    return v['extradata_hash']
def picture(folder,geometry,continuing):
    parts=chunks(folder)
    if not continuing and any(p.exists() for p in parts):
        raise FileExistsError('Select a new --dir, or use --resume to reuse complete matching groups.')
    cache=geometry or folder/'geometry'
    for i,path in zip(range(0,COUNT,STEP),parts):
        if path.exists() and continuing:
            partcheck(path)
            print('Reusing checked group',path.name,flush=True)
            continue
        print('Rendering',path.name,flush=True)
        task('render.py','--cache',cache,'--dest',folder,'--width',W,'--samples',24,
             '--shadow',6144,'--start',i,'--end',i+STEP,'--movie',path,*(['--readonly-cache'] if geometry else []))
        partcheck(path)
def mux(folder,soundtrack,output):
    # Only video from the current 4K renderer goes into the film. The
    # previous master, if given, supplies audio packets exclusively.
    parts=chunks(folder)
    if len(set(map(partcheck,parts)))!=1:raise ValueError('Mismatched H.264 parameters')
    playlist=folder/'uhd.ffconcat'
    listing='ffconcat version 1.0\n'+''.join('file '+p.name+'\nduration 2.000000\n' for p in parts)
    if playlist.exists():
        if playlist.read_text(encoding='ascii')!=listing:raise ValueError('Different edit list already present')
    else:
        with playlist.open('x',encoding='ascii',newline='\n') as f:f.write(listing)
    opts=['-c:a','aac','-b:a','320k','-ar','48000','-ac','2']
    if soundtrack:
        if not any(s.get('codec_name')=='aac' and s.get('sample_rate')=='48000' and s.get('channels')==2
                   and abs(float(s.get('duration',0))-12.)<.00001 for s in info(soundtrack)):
            raise ValueError('Expected the 12 s stereo AAC soundtrack from Tianjian Forward')
        opts=['-c:a','copy']
    call('ffmpeg','-nostdin','-v','error','-xerror','-n','-f','concat','-auto_convert','0',
         '-i',playlist,'-i',soundtrack or folder/'sound.wav','-map','0:v:0','-map','1:a:0',
         '-c:v','copy',*opts,'-map_metadata','-1','-movflags','+faststart',output)
    print('Muxed',output,flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['model','preview','motion','picture','sound','mux','verify','all'])
    p.add_argument('--dir',type=Path,default=ROOT/'work')
    p.add_argument('--geometry',type=Path,help='Optional existing unmodified mesh and AO cache, read-only.')
    p.add_argument('--soundtrack',type=Path,help='Optional 1080p Forward MP4. Copy the original AAC stream.')
    p.add_argument('--film',type=Path,help='Output film path, or the existing master for verify.')
    p.add_argument('--resume',action='store_true',help='Reuse completed groups from the same render in a trusted folder.')
    a=p.parse_args()
    d=a.dir.resolve();d.mkdir(exist_ok=True,parents=True)
    geo=a.geometry.resolve() if a.geometry else None
    out=a.film.resolve() if a.film else d/'Tianjian-Forward-4K.mp4'
    src=a.soundtrack.resolve() if a.soundtrack else None
    if a.mode in ('mux','all'):
        if out.exists():raise FileExistsError(out)
        out.parent.mkdir(parents=True,exist_ok=True)
    stages=['picture']+([] if src else ['sound'])+['mux','verify'] if a.mode=='all' else [a.mode]
    for op in stages:
        if op=='model':task('render.py','--build','--cache',d/'geometry','--dest',d)
        if op in ('preview','motion'):
            args=['--cache',geo or d/'geometry','--dest',d/'preview']+(['--readonly-cache'] if geo else [])
            if op=='preview':
                task('render.py',*args,'--width',W,'--samples',24,'--shadow',6144,'--still',.85,2.46,5.13,7.695,8.34,9.6,10.68,11.98)
            else:
                task('render.py',*args,'--width',960,'--samples',4,'--shadow',4096,'--movie',d/'motion.mp4')
        if op=='picture':picture(d,geo,a.resume)
        if op=='sound':task('sound.py',d/'sound.wav')
        if op=='mux':mux(d,src,out)
        if op=='verify':task('inspect_film.py',out,'--dest',d/'review')
if __name__=='__main__':main()

