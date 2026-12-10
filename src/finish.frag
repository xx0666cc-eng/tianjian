uniform sampler2D frameTex;
uniform float weight;
in vec2 uv;
out vec4 color;
vec3 film(vec3 x){
    x=max(vec3(0.),x-.0012);
    return (x*(2.51*x+.03))/(x*(2.43*x+.59)+.14);
}
void main(){
    vec2 q=uv*2.-1.;
    vec3 c=texture(frameTex,uv).rgb*weight;
    // A very small optical footprint before the print curve suppresses
    // isolated subpixel wire glints and preserves lit keratin boundaries.
    vec2 px=vec2(.71,.71)/resolution;
    vec3 surround=texture(frameTex,uv+px).rgb+texture(frameTex,uv-px).rgb
                 +texture(frameTex,uv+vec2(px.x,-px.y)).rgb+texture(frameTex,uv-vec2(px.x,-px.y)).rgb;
    c=mix(c,.25*surround*weight,.21);
    vec3 acc=vec3(0.);
    vec2 r=vec2(.72,0.);
    float k=1.;
    for(int j=0;j<16;j++){
        vec3 v=texture(frameTex,uv+(r/resolution)*float(j+1)).rgb*weight;
        acc+=max(v-.77,vec3(0.));
        r=mat2(-.73737,.67549,-.67549,-.73737)*r;
    }
    c+=acc*.0038;
    c*=1.-.094*dot(q,q);
    c=film(c*.748);
    float y=dot(c,vec3(.2126,.7152,.0722));
    c=mix(vec3(y),c,.916);
    c=mix(c*vec3(.962,.991,1.016),c*vec3(1.037,1.017,.979),smoothstep(.12,.91,y));
    c=pow(max(vec3(0.),c),vec3(.463));
    c+=.0039*(hash(gl_FragCoord.xy+t*127.)-.5);
    color=vec4(c,1.);
}
