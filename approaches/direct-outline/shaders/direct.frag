#version 330 core
uniform sampler2D u_segments;in vec2 v_font_pos;flat in int v_offset;flat in int v_count;in vec4 v_color;out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_segments,0).x;return texelFetch(u_segments,ivec2(n%width,n/width),0);}
float lineDistance(vec2 p,vec2 a,vec2 b){vec2 d=b-a;float q=clamp(dot(p-a,d)/max(dot(d,d),1e-12),0.0,1.0);return length(p-(a+q*d));}
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
float quadraticDistance(vec2 p,vec2 a,vec2 b,vec2 c){
    float best=0.0, bestD=dot(p-a,p-a);
    for(int j=1;j<=8;j++){float t=float(j)/8.0;vec2 q=quadratic(a,b,c,t);float d=dot(p-q,p-q);if(d<bestD){bestD=d;best=t;}}
    for(int j=0;j<4;j++){vec2 q=quadratic(a,b,c,best);vec2 d1=2.0*(mix(b,c,best)-mix(a,b,best));vec2 d2=2.0*(c-2.0*b+a);float den=dot(d1,d1)+dot(q-p,d2);if(abs(den)>1e-10)best=clamp(best-dot(q-p,d1)/den,0.0,1.0);}
    return length(p-quadratic(a,b,c,best));
}
int lineWinding(vec2 p,vec2 a,vec2 b){if((a.y>p.y)!=(b.y>p.y)){float x=mix(a.x,b.x,(p.y-a.y)/(b.y-a.y));if(x>p.x)return b.y>a.y?1:-1;}return 0;}
int quadraticWinding(vec2 p,vec2 a,vec2 b,vec2 c){
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-p.y;int w=0;
    if(abs(qa)<1e-8){if(abs(qb)>1e-8){float t=-qc/qb;if(t>=0.0&&t<1.0){vec2 q=quadratic(a,b,c,t);if(q.x>p.x)w+=qb>0.0?1:-1;}}}
    else {float disc=qb*qb-4.0*qa*qc;if(disc>=0.0){float root=sqrt(disc);float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);for(int j=0;j<2;j++){float t=j==0?t0:t1;if(t>=0.0&&t<1.0){vec2 q=quadratic(a,b,c,t);float dy=2.0*qa*t+qb;if(q.x>p.x&&abs(dy)>1e-7)w+=dy>0.0?1:-1;}}}}
    return w;
}
void main(){float distanceToEdge=1e30;int winding=0;
    for(int j=0;j<v_count;j++){int n=(v_offset+j)*2;vec4 x=loadTexel(n);vec4 y=loadTexel(n+1);vec2 a=x.xy,b=x.zw,c=y.xy;
        vec2 lo=min(a,min(b,c)),hi=max(a,max(b,c));vec2 delta=max(max(lo-v_font_pos,v_font_pos-hi),vec2(0));bool canImprove=dot(delta,delta)<distanceToEdge*distanceToEdge;
        if(y.z>0.5){if(canImprove)distanceToEdge=min(distanceToEdge,quadraticDistance(v_font_pos,a,b,c));if(v_font_pos.y>=lo.y&&v_font_pos.y<hi.y)winding+=quadraticWinding(v_font_pos,a,b,c);}else{if(canImprove)distanceToEdge=min(distanceToEdge,lineDistance(v_font_pos,a,c));if(v_font_pos.y>=lo.y&&v_font_pos.y<hi.y)winding+=lineWinding(v_font_pos,a,c);}}
    float footprint=max(length(dFdx(v_font_pos))+length(dFdy(v_font_pos)),1e-6);float signedDistance=(winding==0?-distanceToEdge:distanceToEdge)/footprint;float alpha=clamp(0.5+signedDistance,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}
