uniform float t, lid, air, flank, surge, brake, lens, focus;
uniform mat3 B,cam,lightBasis;
uniform vec3 H, camPos,look,lookNear,breath,flow,lightCenter;
uniform vec2 jitter, aperture, resolution;
uniform sampler2D spineTex;
uniform sampler3D noiseTex;
uniform sampler2DShadow shadowTex;
uniform float shadowWidth;
const float aspect=1.77777778;
const vec3 sun=normalize(vec3(-.902,.458,.143));
const vec3 warm=vec3(1.,.739,.451);
const vec3 eyeO=vec3(1.138,.341,.944);
const vec3 NA=vec3(.241,-.0609,3.39209);
const vec3 orbitN=vec3(.523,-.041,.851);
float sat(float a){return clamp(a,0.,1.);}
float sq(float a){return a*a;}
float hash(vec2 p) {
    vec3 p3=fract(vec3(p.xyx)*vec3(.1031,.1030,.0973));
    p3+=dot(p3,p3.yzx+33.33);
    return fract((p3.x+p3.y)*p3.z);
}
vec3 lcoord(vec3 p){
    return transpose(lightBasis)*(p-lightCenter)/vec3(shadowWidth,shadowWidth,25.);
}
vec3 projectCam(vec3 p){return transpose(cam)*(p-camPos);}
vec3 ray(vec2 st){
    return normalize(cam*vec3(((st*2.-1.)-jitter)*vec2(aspect,1.)*lens,-1.));
}
vec4 ns(vec3 p){return textureLod(noiseTex,p/128.,0.);}
float noise(vec3 p){return ns(p).r;}
float fb(vec3 p){return .545*noise(p)+.27*noise(p*2.03+23.3)+.135*noise(p*4.17)+.05*noise(p*8.33);}

