uniform sampler2D sceneTex,depthTex;
in vec2 uv;
out vec4 color;
float dz(vec2 st){return .090009/(1.0001-textureLod(depthTex,st,0.).r);}
float occ(vec3 p,float z){
    vec3 n=normalize(cross(dFdx(p),dFdy(p)));
    float a=0.;
    float h=hash(floor(gl_FragCoord.xy)) *6.28;
    vec2 off=vec2(cos(h),sin(h));
    float mx=clamp(.146/z,1.5/resolution.y,.089);
    for(int i=0;i<18;i++){
        float r=(float(i)+.75)/18.;
        vec2 st=uv+(r*r*mx+.00079)*off*vec2(.5625,1.);
        float z1=dz(st);
        vec3 q=vec3((2.*st-1.-jitter)*vec2(aspect,1.)*lens,-1.)*z1;
        vec3 v=q-p;
        float len=length(v);
        a+=sat(dot(n,v)/(.00002+len)-.095)*(1.-smoothstep(.018,.33,len));
        off=mat2(-.73737,.67549,-.67549,-.73737)*off;
    }
    return max(.29,1.-a*.091);
}
void main(){
    vec3 raydir=ray(uv);
    float z=dz(uv);
    vec3 p=vec3((2.*uv-1.-jitter)*vec2(aspect,1.)*lens,-1.)*z;
    vec3 c=texture(sceneTex,uv).rgb;
    if(z<43.)c*=occ(p,z);
    c=aerial(camPos,raydir,length(p),c);
    color=vec4(c,1.);
}
