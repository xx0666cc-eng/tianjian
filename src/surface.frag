in vec3 wp,wn,obj;
in float skyVis;
in vec4 prop;
in float strain;
in vec3 fibre;
out vec4 color;
float pcf(vec3 p,vec3 n,float nl){
    vec3 v=lcoord(p+n*.006);
    if(max(abs(v.x),abs(v.y))>.995)return 1.;
    v=v*.5+.5;
    v.z-=.000088+.000068*(1.-nl);
    float a=0.;
    float angle=hash(gl_FragCoord.xy)*6.28;
    vec2 spiral=vec2(cos(angle),sin(angle))/shadowWidth*.00056;
    for(int i=0;i<12;i++){
        a+=texture(shadowTex,v+vec3(spiral*sqrt(float(i)+.1),0.));
        spiral=mat2(-.73737,.67549,-.67549,-.73737)*spiral;
    }
    return a/12.;
}
vec3 perturb(vec3 n,float h,float mask){
    vec3 a=dFdx(wp),b=dFdy(wp);
    vec3 r1=cross(b,n),r2=cross(n,a);
    float det=dot(a,r1);
    vec3 d=sign(det)*(r1*dFdx(h)+r2*dFdy(h));
    float anti=smoothstep(.32,.89,abs(dot(n,normalize(camPos-wp))));
    vec3 grad=d/(.00000004+abs(det));
    return normalize(n-mask*(.54+.46*anti)*grad/(1.+.59*length(grad)));
}
float tex(vec3 p){return texture(noiseTex,p/128.).r;}
vec2 cell(vec2 p){
    vec2 g=floor(p), a=fract(p), F=vec2(8.);
    for(int i=-1;i<=1;i++)for(int j=-1;j<=1;j++){
        vec2 o=vec2(i,j);vec2 r=o+.12+.76*vec2(hash(g+o),hash(g+o+11.7))-a;
        float d=dot(r,r);F=vec2(min(F.x,d),min(max(F.x,d),F.y));
    }
    return vec2(sqrt(F.x),sqrt(F.y)-sqrt(F.x));
}
vec3 iris(vec3 n,vec3 view,float side){
    // A convex tear film refracts the view into a deeper iris. Its reflection
    // remains on the external sphere and does not ride on the painted pupil.
    vec3 g=normalize(side<0.?lookNear:look);
    vec3 x=normalize(cross(vec3(0.,1.,0.),g)),y=cross(g,x);
    vec3 local=transpose(B)*n, vn=transpose(B)*view;
    vec3 inside=refract(-vn,local,1./1.376);
    vec3 site=local+inside*(.061+.024*sat(1.-dot(local,vn)));
    vec2 uv=vec2(dot(site,x),dot(site,y))*1.682;
    float r=length(uv);
    vec2 dir=uv/max(r,.0004);
    float irisArc=noise(vec3(dir*18.6,4.65*r+side));
    float crypt=fb(vec3(42.5*dir+irisArc*1.83,8.84*r));
    float groove=noise(vec3(dir*108.+3.73*crypt,6.1*r-.454));
    float flecks=fb(vec3(46.*uv,7.+side*1.8));
    float edge=r-.048*(irisArc-.5)-.019*(crypt-.44);
    // The aperture adapts with a delay as the brow moves out of the cloud's
    // shade. Smaller transients accompany acquisition, braking and exhaling.
    float di=.196-.046*smoothstep(3.92,5.16,t)+.019*smoothstep(6.26,7.87,t);
    di+=.011*exp(-sq((t-2.162)/.373))-.013*exp(-sq((t-7.863)/.225));
    di+=.009*exp(-sq((t-10.282)/.52))+.0028*sin(3.57*t+side*.143);
    float pupil=length(vec2(uv.x*(.89+.755*uv.y*uv.y),uv.y*.465));
    float pp=pupil-.005*(crypt-.5)-.004*(groove-.5);
    float fibres=sat(.017+.38*irisArc+.384*crypt+.29*groove);
    float lacuna=smoothstep(.41,.745,.531*crypt+.469*flecks);
    vec3 amber=mix(vec3(.049,.012,.003),vec3(.351,.116,.031),smoothstep(.204,.791,fibres));
    amber*=.743+.36*groove+.241*lacuna;
    amber+=vec3(.044,.024,.009)*exp(-sq((pp-di-.065-.035*crypt)/.024))*(.175+.825*groove);
    amber*=1.-.812*smoothstep(.404,.578,edge);
    amber*=.836+.27*flecks;
    float border=smoothstep(.45,.596,edge);
    vec3 sclera=mix(vec3(.009,.004,.002),vec3(.016,.009,.007),smoothstep(.47,.927,r));
    float veins=noise(vec3(6.8*local.x+12.*side,local.y*68.+6.9*noise(17.*local),1.));
    sclera*=vec3(1.,.82,.68)*(.804+.4*veins);
    vec3 c=mix(amber,sclera,border);
    c=mix(vec3(.0021,.002,.0026),c,smoothstep(di-.008,di+.006,pp));
    float upper=local.y-.164*side*local.x+.041*lid;
    float cover=mix(.126,.932,smoothstep(.104,-.177,upper));
    c*=cover*(.815+.295*smoothstep(-.216,.18,-uv.y))*(1.171-.05*side);
    // The reflected mountain rim, irregular clouds and a window in the sky.
    vec3 ref=reflect(-view,n);
    float ridge=.006+.065*cos(ref.x*9.)+.058*noise(ref*17.)+.022*noise(ref*65.);
    float crag=smoothstep(ridge-.019,ridge+.021,ref.y);
    float transom=smoothstep(.106,.392,ref.y)*smoothstep(.42,-.26,ref.x);
    vec3 glass=mix(vec3(.024,.016,.014),vec3(.189,.228,.321),crag);
    glass+=vec3(.368,.351,.318)*transom*(.437+.86*fb(ref*6.1));
    float grazing=pow(1.-sat(dot(view,n)),3.);
    float hood=(.233+.767*smoothstep(.256,.058,upper))*(1.-.57*smoothstep(.4,.87,r));
    vec3 sunBreak=normalize(vec3(-.352,.199,.915));
    float spot=length((ref-sunBreak)*vec3(.86,1.46,.96));
    vec3 c1=vec3(.941,.924,.807)*(.49*exp(-sq(spot/.033))+.051*exp(-sq(spot/.098)));
    vec2 window=(transpose(cam)*(ref-view)).xy-vec2(-.142,-.036);
    float hot=exp(-sq(length(window*vec2(1.03,1.32))/.036));
    float pin=exp(-sq(length((window+vec2(-.043,.027))*vec2(.98,1.48))/.018));
    vec3 film=glass*(.259+.298*grazing)+c1*(.425+.855*noise(ref*36.));
    film+=vec3(.603,.667,.701)*(1.62*hot+.73*pin+.096*exp(-sq(length(window)/.071)));
    // Moist shadow on the sclera just inside both corners.
    float edgeFold=smoothstep(.421,.811,abs(local.x-.51*side));
    return (.711+.289*skyVis)*(c+hood*film)*(1.-.371*edgeFold);
}
void main(){
    int m=int(prop.x+.5);
    float seed=prop.y,u=prop.z,v=prop.w;
    vec3 N=normalize(wn),V=normalize(camPos-wp),P=obj;
    float nv=dot(N,V);
    if((m==10||m==23||m==18||m==19||m==20||m==16)&&nv<0.)N=-N;
    float flake=tex(P*43.);
    float grain=tex(P*148.);
    float pore=tex(P*332.);
    float blot=fb(P*3.99);
    float freckle=tex(P*16.6);
    float mott=.52*blot+.25*freckle+.15*flake+.08*grain;
    float height=.0031*(freckle-.5)+.0014*(flake-.5)+.00073*(grain-.5)+.00025*(pore-.5);
    vec3 base=mix(vec3(.334,.317,.268),vec3(.787,.819,.784),sat(.065+mott*1.01));
    float ao=1.,spec=.072,rough=.44,sheen=.0,sub=.08;
    if(m==1||m==2||m==12||m==8||m==13){
        vec3 a=vec3(abs(P.x),P.y,P.z);
        float lip=smoothstep(1.06,3.31,a.z);
        float nearEye=exp(-dot((a-eyeO)*vec3(1.,1.7,1.13),(a-eyeO)*vec3(1.,1.7,1.13))*2.5);
        vec2 U=vec2(a.z-a.x*1.07+a.y*.32,a.y-a.x*.273+a.z*.07);
        vec2 cc=cell(U*mix(16.,29.,lip)+.31*vec2(freckle,flake));
        float dots=smoothstep(.038,.13,cc.y);
        float micro=(.6+.4*sqrt(sat(1.-cc.x)))*dots;
        float fade=smoothstep(.024,.004,length(fwidth(U)));
        base*=.846+.174*micro*fade+.162*(grain-.43)+.217*(freckle-.5);
        height+=.00189*micro*fade+.00023*(pore-.5);
        base=mix(base,mix(vec3(.193,.135,.104),vec3(.625,.535,.402),mott),lip*(.17+.52*smoothstep(3.08,3.74,a.z))+.28*nearEye);
        float mouth=-.452-.122*exp(-sq((P.z-.77)/.711))+.133*smoothstep(1.69,2.435,P.z)-.009*smoothstep(2.57,2.891,P.z)+.032*exp(-sq((a.x-.226)/.091))*smoothstep(2.16,2.53,P.z);
        vec3 no=a-NA-vec3(.01255*sign(P.x),-.0072*sign(P.x),0.);
        float gap=dot(no,normalize(vec3(.618,.489,.689)));
        float mucosa=exp(-dot(no,no)*94.)*smoothstep(.018,-.092,gap);
        base=mix(base,vec3(.027,.014,.011),sat(1.29*mucosa));
        float pad=smoothstep(2.783,3.485,P.z+.178*(freckle-.5)+.298*abs(P.x))*(1.-smoothstep(.298,.486,a.x));
        vec2 hide=vec2(P.x*1.04+.23*P.y-.39*(P.z-3.25)*sign(P.x),P.y+.117*P.x+.14*P.z);
        vec2 pebbleUV=mat2(.887,.461,-.461,.887)*hide*59.+vec2(freckle,flake)*.775;
        float pebbles=cell(pebbleUV).y;
        base*=mix(vec3(1.),vec3(.477,.463,.458)*(.846+.209*smoothstep(.01,.15,pebbles)),pad);
        height+=pad*(.00147*smoothstep(.012,.156,pebbles)+.00046*grain+.00024*freckle);
        rough-=.014*pad;
        spec+=pad*(.008+.023*grain);
        height*=1.-pad*.327;
        float pits=smoothstep(.66,.865,tex(P*65.)*.44+tex(P*111.)*.56)*smoothstep(1.91,3.22,P.z);
        base*=1.-.32*pits;
        height-=.0013*pits;
        base*=mix(vec3(1.),vec3(1.053,.951,.873),smoothstep(.57,.78,.61*blot+.39*freckle));
        mouth-=.201-.054*smoothstep(1.48,3.44,P.z);
        float lining=exp(-abs(P.y-mouth)*37.)*smoothstep(.39,1.14,P.z);
        base*=1.-.62*lining;
        ao*=(1.-.31*nearEye)*(1.-.75*mucosa);
        if(m==8){
            float crumple=fb(vec3(29.*u-6.82*v,3.62*v+5.4,seed*11.));
            vec3 foldSkin=mix(vec3(.157,.068,.043),vec3(.69,.581,.478),smoothstep(.044,.354,v+.14*(crumple-.5)));
            base=mix(vec3(.091,.032,.021),foldSkin,smoothstep(.004,.153,v)*(.72+.51*mott));
            base*=.598+.61*crumple;
            float upper=smoothstep(.275,.475,P.y);
            base=mix(base,vec3(.114,.052,.038)*(.63+.74*crumple),.92*upper);
            base=mix(base,vec3(.394,.266,.187)*(.59+.82*crumple),.531*(1.-upper)*smoothstep(.11,.65,v));
            ao*=.84-.26*upper;
            base*=(.914+.095*sin(v*57.+4.83*flake+u*3.))*(.75+.33*grain);
            height+=.00086*sin(36.*v+freckle*2.)+.00176*noise(vec3(37.*u-3.*v,4.1*v,36.*freckle*.089));
            rough=.528;spec=.032;
        }
        if(m==12){
            base=mix(vec3(.009,.0037,.0029),mix(vec3(.184,.13,.095),vec3(.69,.61,.572),mott),smoothstep(.419,.847,v));ao*=.41+.59*smoothstep(.29,.6,v);rough=.36;
        }
        if(m==13)base*=vec3(.75,.624,.594);
        if(m==2){base*=.609;rough+=.116;spec*=.51;}
        base*=1.-(m==8?.081:.293)*nearEye;
    }
    if(m==3 && strain> -1.5){
        float side=abs(u);
        float line=v+.185*pow(side,1.45);
        float growth=.5+.5*sin(86.*line+3.3*freckle+1.6*grain+4.*seed);
        float veil=tex(vec3(u*7.+seed*80.,v*1.9,seed*95.));
        float stria=tex(vec3(u*61.,v*9.1,seed*109.));
        float rim=smoothstep(.871,1.,v);
        float wear=smoothstep(.56,.86,grain*.57+flake*.43);
        base=mix(vec3(.296,.326,.336),vec3(.874,.826,.746),sat(.135+.423*seed+.489*blot));
        float lamella=tex(vec3(u*83.+seed*49.,line*27.,seed*130.));
        base*=.456+.41*mott+.195*veil+.158*stria+.073*growth+.16*lamella;
        base*=mix(vec3(.955,.97,.988),vec3(1.102,1.043,.937),smoothstep(.42,.81,veil*.7+flake*.3));
        base+=.058*exp(-48.*u*u)+.127*rim*(.47+wear);
        ao*=.32+.68*smoothstep(.065,.62,v+.24*strain);
        ao*=1.-.245*smoothstep(.837,1.,side);
        rough=.257+.195*seed+.118*wear;
        height=height*.57+.00097*stria+.00062*growth+.00133*veil+.00056*lamella;
        spec=.084;sub=.19;
    }
    if(m==3 && strain< -1.5){
        vec3 a=vec3(abs(P.x),P.y,P.z);
        float nearEye=exp(-dot((a-eyeO)*vec3(1.,1.78,1.12),(a-eyeO)*vec3(1.,1.78,1.12))*2.77);
        float r=length(vec2(u,v));
        float contour=smoothstep(.72,1.015,r);
        float wear=tex(vec3(u*8.64+seed*41.,v*7.9+seed*17.,seed*100.));
        float veil=.6*blot+.283*freckle+.117*grain;
        float amberTinge=smoothstep(.43,.717,.63*veil+.37*seed);
        float inc=tex(vec3(41.*u+seed*67.,v*7.3,seed*49.));
        float weather=smoothstep(.48,.697,fb(P*6.7)*.719+grain*.281);
        vec3 bone=mix(vec3(.387,.393,.385),vec3(.836,.793,.687),sat(.069+.194*seed+.735*veil));
        base=bone*(.681+.394*mott+.155*wear+.088*inc);
        base*=mix(vec3(.94,.973,1.014),vec3(1.06,.974,.884),amberTinge);
        base*=1.-.237*weather-.137*smoothstep(2.1,3.061,P.z);
        base*=1.-.297*nearEye;
        base+=vec3(.048,.043,.036)*smoothstep(.818,.971,r)*(.31+.63*wear)*smoothstep(-.11,.76,v);
        float seam=smoothstep(.959,1.043,r);
        ao*=.957-.247*seam-.067*contour-.246*smoothstep(.059,.933,-v);
        rough=.361+.171*seed+.113*weather;
        float groove=tex(vec3(32.*u+seed*41.,6.*v+1.36*wear,61.*seed));
        height=height*.681+.00078*wear+.00036*inc+.00064*weather+.00053*groove;
        base*=.91+.16*groove;
        spec=.035+.024*wear;sub=.114;
    }
    if(m==4||m==5||m==6||m==14){
        float a=u*6.283185;
        float ridges=tex(vec3(sin(a)*17.,cos(a)*17.,v*7.+freckle*.83));
        float strata=tex(vec3(sin(a)*3.,cos(a)*3.,v*53.+.9*ridges));
        if(m==5||m==6){ 
            base=mix(vec3(.099,.034,.012),vec3(.783,.43,.15),sat(.526*mott+.291*ridges+.235*strata+.178*v-.13));
            base*=.815+.35*strata+.17*grain;
            if(m==6)base*=.65;
            spec=.197;rough=.321+.18*grain;
        }else base*=.81+.283*ridges+.083*strata;
        height+=.0029*ridges+.00165*strata;
        if(m==4){
            float folds=noise(vec3(cos(a)*13.9,sin(a)*13.9,v*2.1+seed*23.));
            float crease=smoothstep(.51,.81,folds*.72+.28*grain);
            base*=vec3(.967,.935,.872)*(.911+.212*folds-.139*crease);
            height+=.0026*folds+.0012*crease;
        }
    }
    if(m==9){
        base=vec3(.016,.007,.003);ao=.31;spec=.026;rough=.29;
        if(seed>.5){base=vec3(.055,.027,.016);ao=.6;spec=.14;}
    }
    if(m==10||m==11||m==23){
        float fur=tex(vec3(cos(6.28*u)*19.,sin(6.28*u)*19.,v*4.7+54.*seed));
        base=mix(vec3(.224,.246,.249),vec3(.935,.915,.841),sat(.29+.45*seed+.16*fur+.17*v));
        if(m==10)base*=.509+.636*fur;
        if(m==11)base=mix(vec3(.505,.383,.202),vec3(.831,.778,.631),v+.26*blot);
        ao*=.52+.48*smoothstep(.0,.66,v);sheen=.62;rough=.53;
        if(m==23){ao=.61+.247*smoothstep(.06,.63,v);sheen=.427;base*=.77+.24*fur;}
        if(m==11){base=mix(vec3(.238,.219,.198),base,smoothstep(.014,.27,v));base*=.66+.391*fur;}
        height=m==11?.0009*flake+.00062*grain+.0011*fur:0.;sub=.38;
    }
    if(m==15){base*=.62;ao=.8;}
    if(m==25){
        float split=tex(P*vec3(66.,283.,241.));
        base=mix(vec3(.242,.111,.049),vec3(.79,.549,.286),.67*split+.244*grain+.109*v);
        rough=.69;height=.003*split+.002*grain;ao=.91;spec=.026;
    }
    if(m>=16&&m<=20){
        environment(m,prop,P,N,V,base,rough,height,ao,spec,sub,sheen);
    }
    if(m==7){color=vec4(iris(N,V,sign(obj.x)),1.);return;}
    if(m==1||m==2||m==3||m==4){
        // Pigment groups cross individual plate boundaries, following the bony planes.
        float p1=fb(P*vec3(5.5,8.,4.1)+P.y*.31);
        float pigment=smoothstep(.398,.726,.572*p1+.253*freckle+.175*flake);
        base*=mix(vec3(1.086,1.063,1.026),vec3(.529,.537,.506),pigment);
        float dust=smoothstep(.493,.82,tex(P*67.4)*.54+tex(P*29.4)*.46);
        base*=1.-.16*dust;
        height+=.00056*dust+.00063*pigment;
    }
    // Subcutaneous occlusion under the supraorbital shelf and the malar fold.
    if(m==1 || m==2 || m==8 || (m==3 && strain< -1.5)){
        vec3 d=vec3(abs(P.x),P.y,P.z)-eyeO;
        vec3 R=vec3(dot(d,vec3(.851,0.,-.523)),dot(d,vec3(.021,.999,.035)),dot(d,orbitN));
        float socket=exp(-sq(R.x/.467)-sq((R.y-.013)/.282)-sq((R.z-.245)/.487));
        float cap=exp(-sq((R.y-.17-.22*R.x)/.139)-sq(R.x/.538)-sq((R.z-.264)/.345));
        float plane=exp(-sq((P.y+.287-.365*(abs(P.x)-1.075))/.093)-sq((P.z-.851)/.512)-sq((abs(P.x)-1.18)/.498));
        base*=mix(vec3(1.),vec3(.408,.264,.235),sat(socket*1.03+cap*.34));
        ao*=max(.21,1.-.32*socket-.52*cap-.46*plane);
        base*=mix(vec3(1.),vec3(.411,.462,.553),plane);
    }
    ao*=.165+.835*pow(sat(skyVis),1.72);
    vec3 rawN=N;
    N=perturb(N,height,.927);
    float nl=dot(N,sun);
    float shadow=m==20?1.:pcf(wp,normalize(wn),nl);
    float amb=sat(.431+.516*N.y-.149*N.x);
    vec3 sky=mix(vec3(.034,.041,.052),vec3(.257,.316,.419),amb);
    vec3 bounced=vec3(.017,.016,.014)*sat(.6+.56*N.z);
    // World-space passage of light between cloud banks. All receivers share the same break.
    vec2 lc=vec2(wp.z-.143*wp.x/(-.902),wp.y+.458/.902*wp.x);
    float threads=fb(vec3(lc*vec2(.442,.519)+vec2(.081*t,-.051*t),2.637));
    float band=lc.x-.285*lc.y+.574*(threads-.487);
    float opening=smoothstep(-7.54,-5.204,band)*(1.-smoothstep(-3.282,-1.618,band));
    float sunlight=.284+.268*smoothstep(.246,.773,threads)+.447*opening;
    float edgeOfBank=lc.x-.76*lc.y+.44*(threads-.52);
    sunlight*=1.-.465*smoothstep(-4.15,-2.31,edgeOfBank);
    float horizon=smoothstep(-.041,.32,dot(rawN,sun));
    float facing=sat((nl+sub)/(1.+sub));
    float contact=m==8?.63:1.;
    vec3 key=vec3(1.,.813,.598)*(1.386*sunlight*facing*shadow*(.57+.43*horizon)*contact);
    vec3 refl=reflect(-V,N),halfway=normalize(sun+V);
    float nh=sat(dot(N,halfway)),fres=pow(1.-sat(dot(N,V)),4.);
    float g=sq(rough);
    float gloss=g*g/(3.14159*sq(1.+(g*g-1.)*nh*nh));
    vec3 bank=normalize(vec3(-.824,.493,.236));
    float soft=sat(dot(N,bank));
    float silk=pow(sat(dot(refl,bank)),mix(48.,8.,rough));
    vec3 c=base*((sky+bounced)*ao+key*(.44+.56*ao));
    c+=ao*vec3(.376,.329,.289)*sunlight*(base*(.612*soft*soft)+silk*(spec*1.031+sheen*.22));
    c+=spec*(.511+1.201*fres)*(sky*.537+vec3(.179,.211,.277)*sat(refl.y*1.8))*ao;
    c+=vec3(1.,.814,.609)*min(m==8?.064:1.65,(spec+.072*fres)*gloss*shadow*sat(nl+.063)*1.301)*sunlight*contact;
    c+=sheen*(.24+.19*nl)*shadow*warm*(.21+.469*fres)*(.41+.59*ao);
    if(m==3||m==1||m==4||m==8||m==2){
        float graze=pow(sat(dot(refl,normalize(vec3(.31,.83,.48)))),9.1);
        c+=vec3(.039,.043,.056)*graze*ao;
        float nose=smoothstep(2.966,3.413,P.z);
        c*=mix(vec3(1.),vec3(.757,.816,.891),nose);
    }
    if(m==8){
        // A tucked warm lash line, diagonal small wrinkles and a cooler fold
        // where the lower lid catches indirect bounce from the cheek.
        float l=smoothstep(.316,.178,P.y)*smoothstep(-.074,.066,P.y);
        float f=fb(vec3(27.*u-6.74*v,5.36*v+seed*7.,2.72));
        vec2 k=cell(vec2(20.9*u-3.79*v,5.22*v+.48*u)+vec2(f,flake)*.79);
        float ridges=smoothstep(.004,.205,k.y);
        float tissue=.586+f*.592+.237*ridges+.221*grain;
        float turn=sat(dot(normalize(wn),normalize(vec3(-.81,.326,.762))));
        float lower=l*(.46+.54*smoothstep(.04,.246,v))*(.3+.7*turn)*(.53+.47*sat(.52+P.y*2.1-P.x*.34));
        float line=13.8*u-4.36*v+.39*noise(vec3(16.*u,6.*v,.842))+.137*flake+.21*f;
        float pleat=pow(.5+.5*cos(6.28318*line),1.57);
        float foldMix=.807+.249*pleat+.53*(grain-.46);
        vec3 live=mix(vec3(.141,.059,.036),vec3(.246,.208,.171),smoothstep(.105,.388,v));
        c+=live*lower*(.76+.24*shadow)*(.61+.525*ridges)*foldMix*(.69+.65*grain);
        c+=vec3(.028,.017,.014)*(.52+.71*f)*ao;
        float undercut=exp(-sq((v-.638)/.117))*smoothstep(.36,.112,P.y);
        float notch=smoothstep(-.028,-.63,u)*smoothstep(.19,.43,v)*smoothstep(.348,.164,P.y);
        c*=max(.19,1.-.823*undercut-.52*notch);
        float silkLine=exp(-sq((v-.044)/.045))*smoothstep(.17,.39,P.y);
        c+=vec3(.043,.021,.013)*silkLine;
    }
    if(m==24){
        vec3 a=normalize(wn);
        float gleam=pow(sat(abs(dot(a,normalize(V+vec3(-.26,.29,.79))))),19.);
        float flicker=.167+.833*smoothstep(.371,.68,noise(P*43.));
        c=vec3(.036,.013,.009)+(.035+.29*gleam)*vec3(.866,.829,.71)*flicker;
    }
    if((m==10||m==23)&&dot(fibre,fibre)>.035){
        // Longitudinal lobes of fibrous keratin, using the tangent of each
        // transported strand. The core and the flyaways have independent density.
        vec3 T=normalize(fibre);
        float elevation=dot(halfway,T);
        float da=dot(T,sun);
        float radial=sqrt(max(0.,1.-da*da));
        float L=exp(-sq((elevation-.083)/.161))+.36*exp(-sq((elevation+.231)/.274));
        float side=pow(1.-abs(dot(T,V)),1.37);
        float silk2=tex(vec3(cos(6.283*u)*9.,sin(6.283*u)*9.,v*3.2+seed*97.));
        float fibreTone=.668+.487*seed+.212*silk2;
        float occl=(.231+.769*pow(sat(skyVis),.8))*(.793+.207*smoothstep(.06,.51,v));
        vec3 under=vec3(.074,.084,.098)*(.83+.29*radial)*(.62+.38*side);
        vec3 scatter=vec3(.432,.391,.339)*max(.06,sunlight)*shadow*radial;
        vec3 ribbon=vec3(.406,.345,.278)*(L*sunlight*(.042+.782*shadow));
        vec3 wheel=normalize(vec3(-.127,.759,-.642)+V);
        vec3 cool=vec3(.068,.076,.097)*exp(-sq((dot(wheel,T)+.08)/.231));
        float scale=m==10?.836:1.;
        c=(under+scatter*(.53+.22*side)+ribbon+cool)*occl*scale*fibreTone;
        c+=vec3(.005,.006,.008)*radial;
    }
    if(m==2){
        float sulcus=smoothstep(-.794,-.539,P.y)*smoothstep(.95,2.243,P.z);
        c*=1.-.53*sulcus;
    }
    if(m==11)c*=vec3(.594,.639,.725);
    if(m==1||m==2||m==3||m==4){
        float streak=fb(P*vec3(11.,21.,9.7));
        float chalk=tex(P*104.);
        float patina=smoothstep(.296,.752,.67*streak+.218*freckle+.112*chalk);
        float grime=fb(P*vec3(3.2,4.9,3.5)+vec3(9.,3.5,6.1));
        c*=mix(vec3(.809,.825,.86),vec3(1.028,1.017,.946),patina);
        c*=.837+.228*smoothstep(.29,.722,grime);
        c+=vec3(.009,.007,.005)*sub*ao;
    }
    if(m==23 && dot(fibre,fibre)<.03)c*=.62;
    if(m==18||m==19)c+=.062*warm*base;
    if(m==25)c+=vec3(.159,.133,.078)*base;
    if(m==16)c*=vec3(.656,.639,.636);
    if(m==20)c*=vec3(.53,.592,.721);
    if(m==1||m==9){
        vec3 dp=vec3(abs(P.x),P.y,P.z)-NA;
        float cavity=smoothstep(-.024,-.081,dot(dp,normalize(vec3(.618,.489,.689)))) * (1.-smoothstep(.085,.145,length(dp)));
        c=mix(c,vec3(.009,.006,.005),cavity*.946);
        float alar=exp(-dot(dp,dp)*31.);
        float padGrain=tex(P*46.2);
        float bead=pow(sat(dot(refl,normalize(vec3(-.62,.614,.487)))),23.);
        c+=alar*vec3(.036,.047,.063)*(.062+.25*padGrain+.643*bead)*(.11+.89*smoothstep(-.062,-.002,dp.y));
        c+=vec3(.026,.032,.043)*exp(-dot(dp*vec3(1.,1.68,.814),dp*vec3(1.,1.68,.814))*24.)*smoothstep(.68,1.,noise(P*71.))*smoothstep(.3,.76,N.y);
    }
    color=vec4(max(c,vec3(.00001)),1.);
}
