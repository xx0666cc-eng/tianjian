"""Mux the picture with the original stereo mix. Preserve every video packet."""
from pathlib import Path
import subprocess,argparse
def mux(picture,wave,output):
    output.parent.mkdir(exist_ok=True,parents=True)
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-n','-i',str(picture),'-i',str(wave),
        '-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','320k','-ar','48000','-ac','2',
        '-map_metadata','-1','-movflags','+faststart',str(output)],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ['picture','wave','output']:p.add_argument(s,type=Path)
    mux(**vars(p.parse_args()))
