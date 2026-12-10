in vec3 pos,norm;
in float visibility;
uniform sampler3D cheekTex;
uniform mat3 snag,falling,cutPose;
uniform vec3 stubEnd,brokenEnd,joint,atSeparation;
uniform float splitTime,loadStart;
out float skyVis;
in vec4 att,data;
out vec3 wp,wn,obj;
out vec4 prop;
out float strain;
out vec3 fibre;
vec3 row(float s,float n){return textureLod(spineTex,vec2((clamp(s/85.,0.,1.)*1023.+.5)/1024.,(n+.5)*.25),0.).xyz;}
void main(){
    vec3 p=pos, n=norm;
    skyVis=visibility;
    fibre=vec3(0.);
    int m=int(att.x+.5);
    float d=data.z;
    prop=att;obj=pos;strain=0.;
    if(data.x>.5 && data.x<1.5){
        vec3 mirror=vec3((m==10||m==23)?smoothstep(-.34,.34,p.x)*2.-1.:sign(p.x),1.,1.);
        if(m==3 && data.w>2.5)strain=-2.;
        if(m==8||m==9||m==24){
            float micro=.014*sin(2.28*t+mirror.x*.6)+.021*exp(-pow(abs(t-8.346)/.166,2.));
            float a=(lid+micro)*d;
            p+=vec3(.013*abs(a)*mirror.x,-(d>0.?.174:.062)*a,.031*abs(a));
        }
        if(m==1 || m==12 || (m==3 && p.z>2.) || (m==9 && p.z>2.48)){
            vec3 a=p*mirror-NA-vec3(.01255*mirror.x,-.0072*mirror.x,0.);
            float stretch=(.105*air+.011*sin(t*2.46))*exp(-dot(a,a)*7.);
            p+=mirror*(a*vec3(.82,1.62,.74)+vec3(.075,.074,.029))*stretch;
        }
        if(m==10||m==11||m==23){
            float w=sin(1.92*t+pos.z*1.57-.51*p.y)+.3*sin(4.2*t+2.61*p.z+p.x);
            p+=d*vec3(.027*w-.021*flank+.045*mirror.x*surge,.039*sin(2.13*t+p.x*2.-p.z)-.004*flank+.041*surge-.122*brake,.033*sin(1.61*t+p.x)-.009*flank-.238*surge-.27*brake);
            if(data.w<0.){
                vec2 q=vec2(mod(data.y,1024.),floor(data.y/1024.))*(2./1023.)-1.;
                vec3 tangent=vec3(q,1.-abs(q.x)-abs(q.y));
                if(tangent.z<0.)tangent.xy=(1.-abs(q.yx))*sign(q);
                fibre=B*normalize(tangent);
                // Two travelling bends along the fibre. The root is immobile.
                float phase=-data.w*6.28318;
                float lagPhase=t-1.17*att.w-.083*data.w;
                float loose=att.w*att.w*(.76+.23*cos(phase+.73*att.w));
                float ripple=sin(lagPhase*2.67+1.49*p.z+.51*p.x+.6*phase);
                float wedge=exp(-pow(abs((lagPhase-7.057)/.83),2.));
                float curl=sin(5.68*lagPhase+.43*p.y+.59*p.x+.4*phase)*exp(-pow(abs((lagPhase-7.931)/.777),2.));
                p+=loose*vec3(mirror.x*(.061*ripple+.173*wedge+.051*curl),
                     .054*ripple+.14*wedge+.089*curl+.035*sin(phase+att.w*11.-3.6*t),
                     .093*ripple-.28*wedge-.141*curl);
                p+=air*loose*vec3(.058*mirror.x,-.037,-.084)*smoothstep(.16,1.72,pos.z);
            }
            if(data.w>.5){
                float reach=smoothstep(.563,2.62,abs(pos.x));
                p.y+=reach*(.196*surge-.084*brake+.086*sin(t*2.31+p.x+2.1*att.w));
                p.z-=.192*reach*surge;
                float h=air*(.82+.17*sin(p.z*4.-t*7.));
                p+=h*vec3(.117*mirror.x,-.116,.083)*min(1.,abs(d)*2.);
            }
        }
        wp=H+B*p;wn=B*n;
    }else if(data.x>1.5){
        bool fixedPlate=data.y>=0.;
        float s=fixedPlate?data.y:p.z;
        vec3 x=row(s,1.),y=row(s,2.),z=row(s,3.);
        vec3 c=row(s,0.);
        if((m==10||m==23))p+=d*vec3(.19*sin(t*2.6-p.z*1.14),.087*cos(2.*t-p.z*2.1),0.);
        float a=(s>9.3&&s<11.6||s>40.5&&s<42.5)?smoothstep(.43,2.4,-p.y):0.;
        p.z+=a*.27*sin(t*.98-s*.3);
        float neckMass=1.+.163*exp(-s*.37);
        wp=c+neckMass*(x*p.x+y*p.y)+z*(s-p.z);
        wn=x*n.x+y*n.y-z*n.z;
        if(m==3){
            strain=dot((row(s+.19,3.)-row(s-.19,3.)),x*p.x+y*p.y);
        }
    }else{
        if(data.w>30.5){
            vec3 q=p-joint;
            float age=max(0.,t-splitTime);
            float bend=smoothstep(loadStart,splitTime,t);
            if(data.w<31.5){
                p=stubEnd+snag*q;n=snag*n;
            }else{
                vec3 tuft=vec3(.008,.007,.012)*d*sin(6.9*pos.x+t*4.93+3.721*pos.z);
                tuft+=d*bend*vec3(.016,-.026,-.032)*exp(-age*5.1);
                if(data.w<32.5||age<=0.){
                    float grown=smoothstep(.034,.256,length(q));
                    float transfer=mix(grown,1.,smoothstep(splitTime-.023,splitTime+.012,t));
                    p=brokenEnd+mix(snag*q,falling*q,transfer)+tuft;
                    n=normalize(mix(snag*n,falling*n,transfer));
                    if(t>7.26 && t<7.66 && data.w<32.5){
                        vec3 coord=vec3((p.xy+vec2(1.82,.214))*100.,(t-7.26)*120.);
                        if(all(greaterThan(coord.xy,vec2(0.)))&&all(lessThan(coord.xy,vec2(127.,95.)))){
                            float z=textureLod(cheekTex,(coord+.5)/vec3(128.,96.,49.),0.).r;
                            float reach=max(0.,z+.003-p.z);
                            p.z+=reach;
                            p.y-=reach*.047;
                        }
                    }
                }else{
                    float id=data.y;
                    vec3 h=vec3(hash(vec2(id,1.53)),hash(vec2(id,19.63)),hash(vec2(id,4.67)));
                    vec3 start=atSeparation+cutPose*q;
                    float dt=min(age,.741);
                    vec3 velocity=vec3(-.91+2.13*h.x,-1.34+2.49*h.y,1.359+2.158*h.z);
                    float slip=dt/(1.+.67*dt);
                    p=start+slip*velocity-vec3(0.,4.905*dt*dt,0.);
                    p.xz+=.049*sin(t*vec2(19.31,14.72)+id)*dt;
                    n=cutPose*n;
                }
            }
        }else if(m==18||m==19||m==17){
            if(m!=19){
                float w=smoothstep(-2.56,-1.807,p.x)*smoothstep(-.57,.016,p.y);
                float t0=smoothstep(7.178,7.83,t);
                float dt=max(0.,t-splitTime);
                float shove=t0*(1.+.13*sin(dt*25.8)*exp(-dt*6.49));
                p+=vec3(-.289*shove,.047*shove,.37*shove)*w;
            }
            float f=data.z;
            float a=sin(1.84*t+p.z*1.2+p.x*2.1)+.34*sin(t*3.412-p.x);
            float gust=exp(-pow(abs((t-7.51-.07*p.x)/.334),2.));
            p+=f*vec3(a*.021-.024*gust,.013*sin(t*2.65+p.x*2.)-.016*gust,a*.007+.019*gust);
        }
        wp=p;wn=n;
    }
#ifdef SHADOW
    gl_Position=vec4(lcoord(wp),1.);
#else
    vec3 q=projectCam(wp);
    q.xy-=aperture*(1.+q.z/focus);
    gl_Position=vec4(q.xy/vec2(lens*aspect,lens)-jitter*q.z,-1.0002*q.z-.180018,-q.z);
#endif
}
