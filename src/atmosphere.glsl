// Single scattering in three meteorological layers, then local condensation at the nose.
float bank(vec3 p){
    vec3 q=p*vec3(.127,.192,.132)+vec3(.037*t,3.79,.014*t);
    float f=fb(q+.46*ns(.83*q).bgr);
    float wisps=noise(q*12.3)*.083+noise(q*23.)*.029;
    float h=-6.29+1.71*exp(-sq((p.z+16.)*.18))*smoothstep(-2.8,.3,p.x)+1.85*sin(p.x*.22+p.z*.13)+1.48*cos(p.z*.27)+3.9*smoothstep(17.,43.,-p.z);
    float density=(f+wisps-.562)*4.34+(h-p.y)*.216;
    return smoothstep(-.165,.588,density);
}
vec3 overcast(vec3 p,vec3 d){
    float e=sat((d.y+.073)*1.74);
    vec3 blue=mix(vec3(.569,.69,.824),vec3(.075,.163,.267),pow(e,.57));
    float s=pow(sat(dot(d,normalize(vec3(-.73,.36,-.79)))),5.);
    blue+=vec3(1.17,.691,.347)*(.88*s+2.08*s*s*s*s*s);
    vec3 q=d*3.1/(.126+max(0.,d.y))+vec3(t*.012,6.,11.);
    q.y*=.42;
    float f=fb(q+fb(q*.63)*.78);
    float feather=fb(q*3.42);
    float cloud=smoothstep(.456,.711,f+.21*(feather-.432))*smoothstep(-.06,.18,d.y);
    vec3 layer=mix(vec3(.148,.211,.289),vec3(1.21,.938,.674),sat(.13+.88*s+(.64-f)*1.25));
    return mix(blue,layer,cloud*.91);
}
vec3 breathFog(vec3 o,vec3 d,float z,vec3 c){
    float h=t-9.624;
    if(h<=0.)return c;
    float v=0.;
    for(int side=-1;side<=1;side+=2){
        vec3 nozzle=H+B*(NA*vec3(float(side),1.,1.)+vec3(.01255,-.0072*float(side),0.));
        vec3 dir=normalize(B*vec3(float(side)*.584,-.142,.876));
        float len=min(z,length(nozzle-o)+.044);
        for(int i=0;i<24;i++){
            float a=len*(float(i)+.5)/24.;
            vec3 q=o+a*d-nozzle;
            float x=dot(q,dir);
            float age=h-x*.81;
            if(age<0.||x<-.122)continue;
            float f=smoothstep(.02,.49,age)*(1.-smoothstep(.795,1.813,age));
            float r=.065+x*.18+.018*h;
            vec3 g=q-x*dir-vec3(-.081,-.137,0.)*x*x;
            vec3 b=(q-dir*h*1.29)*6.05;
            float n=fb(b+.76*ns(b*.964).bgr)+.081*noise(17.*b);
            float airmass=smoothstep(.338,.719,n)*exp(-dot(g,g)/(r*r))*f*(1.-smoothstep(.015+x*.034,.119+x*.053,q.y));
            v+=airmass*smoothstep(-.061,.16,x)*exp(-1.56*x)*len/24.;
        }
    }
    return mix(c,vec3(.627,.58,.533),1.-exp(-v*1.456));
}
vec3 aerial(vec3 o,vec3 d,float z,vec3 c){
    float glow=sat(.19-.82*d.x+.11*d.y);
    vec3 sky=mix(vec3(.102,.171,.263),vec3(.424,.375,.302),glow*.586);
    if(z>750.)c=overcast(o,d)*vec3(.34,.362,.406);
    else {
        float haze=1.-exp(-max(z-2.,0.)*.00217-max(z-12.,0.)*.004);
        c=mix(c,sky,haze);
        float valley=smoothstep(10.5,22.,z)*smoothstep(.142,-.193,d.y);
        c=mix(c,vec3(.123,.174,.221),.148*valley);
    }
    float tr=1.;
    vec3 add=vec3(0.);
    if(z>5.8 && d.y<.49){
        float L=min(z,173.);
        float dst=5.76;
        float j=fract(hash(floor(gl_FragCoord.xy))+.5*resolution.x*jitter.x)-.5;
        for(int i=0;i<95;i++){
            if(dst>=L||tr<.012)break;
            float stepLen=min(L-dst,.207+dst*.041);
            vec3 p=o+d*(dst+stepLen*(.5+.79*j));
            if(p.y>6.9)break;
            float density=bank(p);
            if(density>.003){
                float sh=bank(p+sun*1.87)*.52+bank(p+sun*4.18)*.48;
                float lit=exp(-sh*3.49);
                float elev=sat(.76+p.y*.073);
                vec3 ambient=mix(vec3(.061,.089,.127),vec3(.17,.228,.316),elev);
                vec3 col=ambient+vec3(.479,.389,.321)*lit*(.676+.389*glow);
                col=mix(col,sky,.68*(1.-exp(-.011*dst)));
                float a=1.-exp(-stepLen*density*(.373+.121*elev));
                add+=a*tr*col;tr*=1.-a;
            }
            dst+=stepLen;
        }
    }
    c=c*tr+add;
    if(z>3.4){
        vec3 w=o+d*min(z*.83,8.6)+vec3(.21*t,0.,.031*t);
        float f=smoothstep(.36,.69,fb(w*.72)+.23*fb(w*2.51));
        float mist=.163*f*smoothstep(3.4,17.,z)*smoothstep(.13,-.36,d.y);
        c=mix(c,sky,mist);
    }
    return breathFog(o,d,z,c);
}
