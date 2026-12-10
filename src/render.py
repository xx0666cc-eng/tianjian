"""Tianjian offline WGL/GL renderer. Run from any directory using Python 3.12."""
from pathlib import Path
import os,sys,argparse,subprocess,time,shutil,math
import numpy as np
import moderngl as gl
from PIL import Image
from motion import *
import mesh
from breakage import uniforms_at, contact_volume
ROOT=Path(__file__).resolve().parent
def src(f):return (ROOT/f).read_text(encoding='utf-8')+'\n'
def scenes(cache,stage):
    from sculpt import build_head
    from creature import head_hair,body
    tasks=[('head',build_head),('head_hair',head_hair),('body',body)]
    if not stage:
        from valley import cliff,pine,peaks
        tasks += [('cliff',cliff),('pine',pine),('peaks',peaks)]
    for j,(name,build) in enumerate(tasks):
        mesh.rng.bit_generator.state=np.random.default_rng(782009+j*193).bit_generator.state
        file=cache/(name+'.npz')
        if not file.exists() or max((ROOT/a).stat().st_mtime for a in ['mesh.py',Path(sys.modules[build.__module__].__file__).name]+(['motion.py','dermis.py','anatomy.py'] if name=='head' else ['groom.py','anatomy.py'] if name=='head_hair' else ['breakage.py'] if name=='pine' else []))>file.stat().st_mtime:
            print('modelling',name,flush=True)
            v,f=build()
            assert np.isfinite(v).all() and f.max()<len(v)
            np.savez(file,v=v,f=f)
        else:
            with np.load(file) as g:v,f=g['v'],g['f']
        print(name,len(v),'vertices',len(f)//3,'triangles',flush=True)
        yield name,v,f
def uniforms(prog,values):
    for k,v in values.items():
        if k not in prog:continue
        if np.ndim(v)==2:prog[k].write(np.ascontiguousarray(v.T,dtype='f4'))
        elif np.ndim(v)==1:prog[k].value=tuple(v)
        else:prog[k].value=v
def halton(i,b):
    x=0.;d=1
    while i:
        i,r=divmod(i,b);d*=b
        x+=r/d
    return x
class Render:
    def __init__(self,args):
        self.cfg=args
        self.W=args.width;self.H=self.W*9//16;size=(self.W,self.H)
        self.c=c=gl.create_standalone_context(require=430)
        print(c.info['GL_RENDERER'],c.info['GL_VERSION'],flush=True)
        head='#version 430 core\n'+src('common.glsl')
        self.shadow=c.program(vertex_shader=head+'#define SHADOW\n'+src('mesh.vert'),fragment_shader='#version 430 core\nvoid main(){}')
        self.prog=c.program(vertex_shader=head+src('mesh.vert'),fragment_shader=head+src('environment.glsl')+src('surface.frag'))
        self.post=c.program(vertex_shader=head+src('quad.vert'),fragment_shader=head+src('atmosphere.glsl')+src('post.frag'))
        self.finish=c.program(vertex_shader=head+src('quad.vert'),fragment_shader=head+src('finish.frag'))
        self.pass1=c.vertex_array(self.post,[]);self.pass2=c.vertex_array(self.finish,[])
        self.vaos={self.shadow:[],self.prog:[]}
        from occlusion import bake
        if getattr(args,'readonly_cache',False):
            # Use the already generated meshes and sky visibility, without ever
            # updating the source project's caches during a performance retake.
            geos={};ao={}
            for name in ('head','head_hair','body','cliff','pine','peaks'):
                with np.load(args.cache/(name+'.npz')) as g:
                    geos[name]=(g['v'],g['f'])
            for base in ('head','body','cliff'):
                with np.load(args.cache/('sky_'+base+'.npz')) as g:
                    for name in g.files:
                        ao[name]=g[name]
                        assert ao[name].shape==(len(geos[name][0]),)
            assert set(ao)==set(geos)-{'peaks'}
        else:
            geos={name:(v,f) for name,v,f in scenes(args.cache,args.stage)}
            ao=bake(c,geos,args.cache)
        for name,(v,f) in geos.items():
            vb=c.buffer(v);ib=c.buffer(f);ab=c.buffer(ao.get(name,np.ones(len(v),'f4')))
            for pr in self.vaos:
                if name=='peaks' and pr is self.shadow:continue
                buf=[];names=[]
                for fmt,a in [('3f','pos'),('3f','norm'),('4f','att'),('4f','data')]:
                    if a in pr:buf.append(fmt);names.append(a)
                    else:buf.append(str(int(fmt[0])*4)+'x')
                layout=[(vb,' '.join(buf),*names)]
                if 'visibility' in pr:layout.append((ab,'1f','visibility'))
                vao=c.vertex_array(pr,layout,ib)
                self.vaos[pr].append(vao)
        pad=contact_volume(geos['head'][0])
        self.collision=c.texture3d((128,96,49),1,pad,dtype='f4')
        self.collision.repeat_x=self.collision.repeat_y=self.collision.repeat_z=False
        self.collision.filter=(gl.LINEAR,gl.LINEAR)
        self.spine=c.texture((1024,4),3,dtype='f4')
        self.spine.repeat_x=False;self.spine.repeat_y=False
        self.noise=c.texture3d((128,128,128),4,np.random.default_rng(8888).integers(0,256,(128,128,128,4),dtype='u1'))
        self.noise.build_mipmaps()
        self.noise.filter=(gl.LINEAR_MIPMAP_LINEAR,gl.LINEAR)
        self.zshadow=c.depth_texture((args.shadow,)*2)
        self.zshadow.repeat_x=False;self.zshadow.repeat_y=False
        self.zshadow.compare_func='<='
        self.shade=c.framebuffer(depth_attachment=self.zshadow)
        self.tex=c.texture(size,4,dtype='f2')
        self.depth=c.depth_texture(size)
        self.depth.compare_func=''
        self.depth.filter=(gl.NEAREST,gl.NEAREST)
        self.scene=c.framebuffer([self.tex],self.depth)
        self.acc=c.texture(size,4,dtype='f2')
        self.accum=c.framebuffer([self.acc])
        self.final=c.framebuffer([c.texture(size,4,dtype='f1')])
        self.bindings=dict(spineTex=0,noiseTex=1,shadowTex=2,sceneTex=3,depthTex=4,frameTex=5,cheekTex=7)
        for tex in (self.tex,self.acc,self.depth):tex.repeat_x=False;tex.repeat_y=False
        for pr in (self.prog,self.shadow,self.post,self.finish):uniforms(pr,self.bindings)
        sun=unit(V(-.902,.458,.143));x=unit(np.cross(sun,[0,1,0]));z=-sun
        self.light=np.stack([x,np.cross(z,x),z],1)
    def frame(self,t,spp=None):
        n=spp or self.cfg.samples
        self.accum.clear()
        c=self.c
        self.collision.use(7);self.spine.use(0);self.noise.use(1);self.zshadow.use(2)
        for j in range(n):
            tj=t+((j+.5)/n-.5)*.48/60.
            info=action(tj)
            info.update(uniforms_at(tj))
            main=info['H']+info['B']@NEAR
            dist=-np.dot(main-info['camPos'],info['cam'][:,2])
            jx,jy,ax,ay=0,0,0,0
            if n>1:
                jx=((j*.754877666+.5/n)%1)-.5
                jy=((j*.569840296+.32)%1)-.5
                if n==4:jx,jy=[(-.375,-.125),(.125,-.375),(-.125,.375),(.375,.125)][j]
                if n>=12:jx,jy=((j+.5)/n)-.5,((j*7%n+.5)/n)-.5
                if n==8:jx,jy=[(.0625,-.1875),(-.0625,.1875),(.3125,.0625),(-.1875,-.3125),(-.3125,.3125),(-.4375,-.0625),(.1875,.4375),(.4375,-.4375)][j]
                ax=.0074*math.sqrt((j+.5)/n)*cos(j*2.4);ay=.0074*math.sqrt((j+.5)/n)*sin(j*2.4)
            info.update(resolution=(self.W,self.H),lens=np.tan(np.radians(FOV*.5)),focus=dist,aperture=(ax,ay),jitter=(2*jx/self.W,2*jy/self.H),lightBasis=self.light,lightCenter=info['H']*.73+V(0,0,-.35),shadowWidth=7.81)
            self.spine.write(spine(tj))
            c.enable_only(gl.DEPTH_TEST)
            if j==0 or (n>=12 and j%max(1,n//(3 if n>=24 else 2))==0):
                self.shade.use();self.shade.clear()
                uniforms(self.shadow,info)
                for a in self.vaos[self.shadow]:a.render()
            self.scene.use();self.scene.clear()
            uniforms(self.prog,info)
            for a in self.vaos[self.prog]:a.render()
            c.enable_only(gl.BLEND);c.blend_func=gl.ONE,gl.ONE
            self.accum.use()
            self.tex.use(3);self.depth.use(4)
            uniforms(self.post,info);self.pass1.render(vertices=3)
        c.enable_only(0);self.final.use()
        self.acc.use(5);uniforms(self.finish,dict(resolution=(self.W,self.H),t=t,weight=1/n))
        self.pass2.render(vertices=3)
        return self.final.read(components=3,alignment=1)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=Path('work/geo'));p.add_argument('--dest',type=Path,default=Path('work'))
    p.add_argument('--width',type=int,default=3840);p.add_argument('--shadow',type=int,default=6144)
    p.add_argument('--samples',type=int,default=24);p.add_argument('--stage',action='store_true');p.add_argument('--build',action='store_true')
    p.add_argument('--readonly-cache',action='store_true',help='Use existing geometry and baked AO unchanged.')
    p.add_argument('--still',nargs='+',type=float)
    p.add_argument('--movie',type=Path);p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=720)
    args=p.parse_args()
    if args.readonly_cache:
        if not args.cache.is_dir() or args.build or args.stage:raise ValueError('Read-only rendering needs a complete cache')
    else:args.cache.mkdir(parents=True,exist_ok=True)
    args.dest.mkdir(parents=True,exist_ok=True)
    if args.build:
        for _ in scenes(args.cache,args.stage):pass
        return
    R=Render(args)
    if args.movie:
        args.movie.parent.mkdir(parents=True,exist_ok=True)
        cmd=['ffmpeg','-loglevel','warning','-hide_banner','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{R.W}x{R.H}','-r','60','-i','-','-vf','vflip,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1','-c:v','libx264','-crf','14','-preset','medium','-threads','8','-profile:v','high','-level:v','5.2','-maxrate','180M','-bufsize','200M','-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-movflags','+faststart',str(args.movie)]
        pipe=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        before=time.monotonic()
        try:
            for i in range(args.start,args.end):
                data=R.frame(i/60.)
                pipe.stdin.write(data)
                if i%10==0 or i==args.end-1:print(i+1,'/',args.end,'elapsed',round(time.monotonic()-before,2),'s',flush=True)
        finally:
            pipe.stdin.close()
            if pipe.wait():raise RuntimeError('encoder failed')
    else:
        for t in args.still or [0,1,2.5,4,6,8,10.3,11.95]:
            start=time.monotonic();pix=R.frame(t)
            img=Image.frombytes('RGB',(R.W,R.H),pix).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            img.save(args.dest/('shot_%05d.png'%round(t*100)))
            print('t',t,'time',round(time.monotonic()-start,3),flush=True)
if __name__=='__main__':main()

