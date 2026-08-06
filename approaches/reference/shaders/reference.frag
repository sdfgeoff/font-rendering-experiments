#version 330 core
uniform sampler2D u_segments;in vec2 v_font_pos;flat in int v_offset;flat in int v_count;in vec4 v_color;out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_segments,0).x;return texelFetch(u_segments,ivec2(n%width,n/width),0);}
vec2 quadratic(vec2 a,vec2 b,vec2 c,float t){return mix(mix(a,b,t),mix(b,c,t),t);}
int lineWinding(vec2 p,vec2 a,vec2 b){if((a.y>p.y)!=(b.y>p.y)){float x=mix(a.x,b.x,(p.y-a.y)/(b.y-a.y));if(x>p.x)return b.y>a.y?1:-1;}return 0;}
bool usesRoot(float t,float dy){const float e=1e-6;if(t>e&&t<1.0-e)return true;if(abs(t)<=e)return dy>0.0;if(abs(t-1.0)<=e)return dy<0.0;return false;}
int quadraticWinding(vec2 p,vec2 a,vec2 b,vec2 c){
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-p.y;int w=0;
    if(abs(qa)<1e-8){if(abs(qb)>1e-8){float t=-qc/qb;float dy=qb;if(usesRoot(t,dy)){vec2 q=quadratic(a,b,c,t);if(q.x>p.x)w+=dy>0.0?1:-1;}}}
    else{float disc=qb*qb-4.0*qa*qc;if(disc>=0.0){float root=sqrt(disc);float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);for(int k=0;k<2;k++){float t=k==0?t0:t1;float dy=2.0*qa*t+qb;if(usesRoot(t,dy)){vec2 q=quadratic(a,b,c,t);if(q.x>p.x&&abs(dy)>1e-7)w+=dy>0.0?1:-1;}}}}
    return w;
}
float insideGlyph(vec2 p){int winding=0;
    for(int j=0;j<v_count;j++){int n=(v_offset+j)*2;vec4 x=loadTexel(n);vec4 y=loadTexel(n+1);vec2 a=x.xy,b=x.zw,c=y.xy;
        vec2 lo=min(a,min(b,c)),hi=max(a,max(b,c));if(p.y<lo.y||p.y>hi.y)continue;
        winding+=y.z>0.5?quadraticWinding(p,a,b,c):lineWinding(p,a,c);
    }
    return float(winding!=0);
}
void main(){vec2 dx=dFdx(v_font_pos),dy=dFdy(v_font_pos);float coverage=0.0;
    for(int sy=0;sy<__SAMPLE_GRID__;sy++)for(int sx=0;sx<__SAMPLE_GRID__;sx++){
        vec2 offset=(vec2(sx,sy)+vec2(0.5))/float(__SAMPLE_GRID__)-vec2(0.5);
        coverage+=insideGlyph(v_font_pos+dx*offset.x+dy*offset.y);
    }
    float alpha=coverage/float(__SAMPLE_COUNT__)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}
