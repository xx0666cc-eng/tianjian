"""Bake geometric sky visibility on original vertices using Fibonacci hemisphere quadrature.
The deformation shader carries it with the surface. No screen-space history or frame feedback.
"""
import numpy as np
import moderngl as gl
import math
from motion import unit,V
VERT="""#version 430
in vec3 xyz;
uniform mat3 basis;
uniform vec3 center;
uniform float halfWidth;
void main(){gl_Position=vec4(transpose(basis)*(xyz-center)/halfWidth,1.);}
"""
EVAL="""#version 430
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Points {float points[];};
layout(std430,binding=1) buffer Sums {vec2 sums[];};
uniform sampler2D depthTile;
uniform vec3 center;
uniform float halfWidth;
uniform mat3 basis;
uniform int count;
uniform float bias;
uniform float decay;
void main(){
    uint i=gl_GlobalInvocationID.x;
    if (i>=count) return;
    vec3 p=vec3(points[6*i],points[6*i+1],points[6*i+2]);
    vec3 n=vec3(points[6*i+3],points[6*i+4],points[6*i+5]);
    float f=max(0.,dot(n,-basis[2]));
    if(f==0.)return;
    vec3 q=.5+.5*(transpose(basis)*(p-center+n*bias)/halfWidth);
    if(any(lessThan(q,vec3(.001)))||any(greaterThan(q,vec3(.999))))return;
    float dz=(q.z-textureLod(depthTile,q.xy,0.).r)*halfWidth*2.;
    float w=f*(1.-.28*basis[2].y);
    float occ=smoothstep(bias*.17,bias*1.2,dz)*exp(-max(0.,dz)*decay);
    sums[i]+=vec2(w*occ,w);
}
"""
def bake(c,geos,cache,samples=112):
    vs=c.program(vertex_shader=VERT,fragment_shader='#version 430\nvoid main(){}')
    cs=c.compute_shader(EVAL)
    d=c.depth_texture((2048,2048));d.compare_func='';d.filter=(gl.NEAREST,gl.NEAREST)
    fb=c.framebuffer(depth_attachment=d)
    out={}
    for names,o,scale,bias,decay in [(('head','head_hair'),[0,0,.54],4.49,.0049,1.04),(('cliff','pine'),[-.47,-.41,-2.59],4.91,.0065,.86),(('body',),[0,0,5.],8.48,.0098,1.44)]:
        keys=[k for k in names if k in geos]
        if not keys:continue
        path=cache/('sky_'+keys[0]+'.npz')
        if path.exists() and path.stat().st_mtime>max((cache/(k+'.npz')).stat().st_mtime for k in keys):
            with np.load(path) as g:out.update({k:g[k] for k in keys})
            continue
        print('sky visibility',keys,flush=True)
        vv=[];ii=[];j=0
        for k in keys:
            va,ix=geos[k];vv.append(va[:,:6]);ii.append(ix+j);j+=len(va)
        v=np.ascontiguousarray(np.concatenate(vv),'f4')
        idx=np.concatenate(ii).astype('u4')
        vb=c.buffer(v);ib=c.buffer(idx)
        sb=c.buffer(np.zeros((len(v),2),'f4'))
        vb.bind_to_storage_buffer(0);sb.bind_to_storage_buffer(1)
        vao=c.vertex_array(vs,[(vb,'3f 12x','xyz')],ib)
        for pr in [vs,cs]:
            pr['center'].value=o;pr['halfWidth'].value=scale
        cs['bias'].value=bias;cs['decay'].value=decay;cs['count'].value=len(v);cs['depthTile'].value=6
        for j in range(samples):
            y=1-2*(j+.5)/samples
            r=math.sqrt(1-y*y);phi=j*2.39996323
            z=V(r*math.cos(phi),y,r*math.sin(phi))
            x=unit(np.cross([0,1,0],z))
            b=np.array([x,np.cross(z,x),z],'f4')
            for pr in [vs,cs]:pr['basis'].write(b)
            c.enable_only(gl.DEPTH_TEST);fb.use();fb.clear();vao.render()
            d.use(6);cs.run(group_x=(len(v)+127)//128);c.memory_barrier()
        ao=np.frombuffer(sb.read(),'f4').reshape(-1,2)
        val=1.-ao[:,0]/np.maximum(ao[:,1],.01)
        j=0
        for k in keys:
            count=len(geos[k][0]);out[k]=val[j:j+count].copy();j+=count
        np.savez(path,**{k:out[k] for k in keys})
        for item in [vao,vb,ib,sb]:item.release()
    fb.release();d.release();vs.release();cs.release()
    return out
