void environment(int m,vec4 prop,vec3 p,vec3 n,vec3 V,inout vec3 base,inout float rough,inout float height,inout float ao,inout float spec,inout float sub,inout float sheen) {
    vec3 q=p;
    float a=fb(q*3.1);
    float s=texture(noiseTex,q*27./128.).y;
    float grain=texture(noiseTex,q*177./128.).b;
    if(m==16){
        vec3 q=p*vec3(1.,1.27,1.);
        vec3 w=q+vec3(.077*fb(q*3.5),.043*fb(q*8.),0.);
        float band=w.y-.357*w.x+.14*w.z;
        float sed=fb(vec3(w.x*7.,band*67.,w.z*7.));
        float r=fb(w*23.61);
        float d=abs(.5-noise(w*vec3(11.,13.,10.)));
        float vein=smoothstep(.083,.009,d);
        float fine=texture(noiseTex,(q*vec3(319.,343.,249.))/128.).b;
        float crack=1.-.57*exp(-sq((sed-.316)/.027));
        float layer=1.-.31*exp(-sq((r-.34)/.034));
        float iron=smoothstep(.48,.668,a+.1*(sed-.5));
        base=mix(vec3(.064,.076,.083),vec3(.275,.237,.187),sat(.24+.9*r+.51*s-.32));
        base=mix(base,vec3(.254,.132,.06),.59*iron);
        base*=crack*layer*(.39+.47*sed+.48*r+.26*grain+.36*(fine-.5))*(.71+.48*prop.y);
        base+=vec3(.076,.058,.036)*vein*(.28+.72*s);
        float lichen=smoothstep(.578,.664,.6*fb(p*8.)+.3*fb(p*39.)+.1*grain+.046*n.y);
        base=mix(base,vec3(.215,.221,.112)*(.36+1.12*grain),.81*lichen);
        height=.041*sed+.027*r+.008*s+.0059*grain+.0032*fine+.003*vein;
        rough=.74;spec=.028;sub=.034;
    }
    if(m==17){
        float bark=fb(vec3(p.x*30.,p.y*8.,p.z*30.));
        float bands=texture(noiseTex,vec3(prop.z*16.,prop.w*9.,prop.y*9.)/128.).x;
        base=mix(vec3(.029,.018,.011),vec3(.257,.154,.078),sat(.085+.83*bark+.68*s-.33));
        base*=.35+.61*grain+.49*bands;
        height=.011*bark+.007*s+.006*bands+.0038*grain;
        spec=.022;rough=.77;
    }
    if(m==18||m==19){
        float tip=smoothstep(.01,.91,prop.w);
        base=mix(vec3(.014,.028,.018),vec3(.116,.17,.049),.58*prop.y+.39*tip);
        if(m==19)base=mix(vec3(.051,.043,.012),vec3(.347,.283,.127),prop.y);
        base*=.59+.53*grain+.36*tip;
        sub=.19;spec=.019;rough=.62;ao=.68+.3*tip;height=0.;
    }
    if(m==20){
        float stone=fb(q*.62);
        float strata=fb(q*vec3(1.64,.36,1.64));
        float slope=smoothstep(.36,.93,n.y+.21*stone);
        base=mix(vec3(.096,.105,.117),vec3(.029,.056,.043),slope);
        base*=.54+.64*stone+.41*strata;
        height=.098*strata+.12*stone+.025*s;
        spec=.016;rough=.83;sub=0.;
    }
}
