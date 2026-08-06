#version 330 core
uniform sampler2D u_strips;
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_strip_start;
flat in int v_strip_count;
out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_strips,0).x;return texelFetch(u_strips,ivec2(n%width,n/width),0);}
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
float curveX(vec4 q0,vec4 q1,float y){
    vec2 a=q0.xy,b=q0.zw,c=q1.xy;
    if(q1.z<0.5){float denominator=c.y-a.y;return abs(denominator)<1e-7?a.x:mix(a,c,(y-a.y)/denominator).x;}
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y,t;
    if(abs(qa)<1e-7)t=-qc/qb;
    else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}
    return quadratic(a,b,c,t).x;
}
float insideGlyph(vec2 p){
    float inside=0.0;
    for(int i=0;i<v_strip_count;i++){
        int base=(v_strip_start+i)*5;
        vec4 bounds=loadTexel(base+4);
        if(p.y<bounds.x||p.y>bounds.y||p.x<bounds.z||p.x>bounds.w)continue;
        vec4 l0=loadTexel(base),l1=loadTexel(base+1),r0=loadTexel(base+2),r1=loadTexel(base+3);
        float xl=curveX(l0,l1,p.y),xr=curveX(r0,r1,p.y);
        if(xl>xr){float swap=xl;xl=xr;xr=swap;}
        inside=max(inside,float(p.x>=xl&&p.x<=xr));
    }
    return inside;
}
void main(){
    vec2 dx=dFdx(v_font_pos),dy=dFdy(v_font_pos);
    float alpha=0.0;
    for(int y=0;y<4;y++)for(int x=0;x<4;x++){
        vec2 offset=(vec2(x,y)+vec2(0.5))/4.0-vec2(0.5);
        alpha+=insideGlyph(v_font_pos+dx*offset.x+dy*offset.y);
    }
    alpha=alpha/16.0*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}
