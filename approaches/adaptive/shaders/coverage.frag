#version 330 core
uniform sampler2D u_curves;
uniform sampler2D u_bands;
uniform usampler2D u_indices;
flat in ivec2 v_band_start;
flat in ivec2 v_band_count;
flat in int v_segment_start;
flat in vec4 v_bounds;
in vec2 v_point;
in vec4 v_color;
out vec4 color;
vec4 fetchCurve(int i){ivec2 s=textureSize(u_curves,0);return texelFetch(u_curves,ivec2(i%s.x,i/s.x),0);}
vec2 fetchBand(int i){ivec2 s=textureSize(u_bands,0);return texelFetch(u_bands,ivec2(i%s.x,i/s.x),0).xy;}
int fetchIndex(int i){ivec2 s=textureSize(u_indices,0);return int(texelFetch(u_indices,ivec2(i%s.x,i/s.x),0).x);}
uint rootCode(float a,float b,float c){uint i1=floatBitsToUint(a)>>31u;uint i2=floatBitsToUint(b)>>30u;uint i3=floatBitsToUint(c)>>29u;
 uint shift=(i2&2u)|(i1&~2u);shift=(i3&4u)|(shift&~4u);return (0x2E74u>>shift)&0x0101u;}
vec2 solveHorizontal(vec4 p12,vec2 p3){vec2 a=p12.xy-p12.zw*2.0+p3;vec2 b=p12.xy-p12.zw;float t1,t2;
 if(abs(a.y)<1.0/65536.0){t1=t2=abs(b.y)>1e-12?p12.y/(2.0*b.y):0.0;}else{float d=sqrt(max(b.y*b.y-a.y*p12.y,0.0));t1=(b.y-d)/a.y;t2=(b.y+d)/a.y;}
 return vec2((a.x*t1-b.x*2.0)*t1+p12.x,(a.x*t2-b.x*2.0)*t2+p12.x);}
vec2 solveVertical(vec4 p12,vec2 p3){vec2 a=p12.xy-p12.zw*2.0+p3;vec2 b=p12.xy-p12.zw;float t1,t2;
 if(abs(a.x)<1.0/65536.0){t1=t2=abs(b.x)>1e-12?p12.x/(2.0*b.x):0.0;}else{float d=sqrt(max(b.x*b.x-a.x*p12.x,0.0));t1=(b.x-d)/a.x;t2=(b.x+d)/a.x;}
 return vec2((a.y*t1-b.y*2.0)*t1+p12.y,(a.y*t2-b.y*2.0)*t2+p12.y);}
void main(){vec2 pixelsPerUnit=1.0/max(fwidth(v_point),vec2(1e-9));vec2 relative=(v_point-v_bounds.xy)/max(v_bounds.zw,vec2(1.0));
 int hband=clamp(int(floor(relative.y*float(v_band_count.x))),0,v_band_count.x-1);
 int vband=clamp(int(floor(relative.x*float(v_band_count.y))),0,v_band_count.y-1);
 vec2 h=fetchBand(v_band_start.x+hband);int hstart=int(h.x+0.5),hcount=int(h.y+0.5);float xcov=0.0,xwgt=0.0;
 for(int i=0;i<hcount;i++){int index=(v_segment_start+fetchIndex(hstart+i))*2;vec4 p12=fetchCurve(index)-v_point.xyxy;vec2 p3=fetchCurve(index+1).xy-v_point;
  if(max(max(p12.x,p12.z),p3.x)*pixelsPerUnit.x < -0.5)break;uint code=rootCode(p12.y,p12.w,p3.y);if(code!=0u){vec2 r=solveHorizontal(p12,p3)*pixelsPerUnit.x;
   if((code&1u)!=0u){xcov+=clamp(r.x+0.5,0.0,1.0);xwgt=max(xwgt,clamp(1.0-abs(r.x)*2.0,0.0,1.0));}
   if(code>1u){xcov-=clamp(r.y+0.5,0.0,1.0);xwgt=max(xwgt,clamp(1.0-abs(r.y)*2.0,0.0,1.0));}}}
 vec2 v=fetchBand(v_band_start.y+vband);int vstart=int(v.x+0.5),vcount=int(v.y+0.5);float ycov=0.0,ywgt=0.0;
 for(int i=0;i<vcount;i++){int index=(v_segment_start+fetchIndex(vstart+i))*2;vec4 p12=fetchCurve(index)-v_point.xyxy;vec2 p3=fetchCurve(index+1).xy-v_point;
  if(max(max(p12.y,p12.w),p3.y)*pixelsPerUnit.y < -0.5)break;uint code=rootCode(p12.x,p12.z,p3.x);if(code!=0u){vec2 r=solveVertical(p12,p3)*pixelsPerUnit.y;
   if((code&1u)!=0u){ycov-=clamp(r.x+0.5,0.0,1.0);ywgt=max(ywgt,clamp(1.0-abs(r.x)*2.0,0.0,1.0));}
   if(code>1u){ycov+=clamp(r.y+0.5,0.0,1.0);ywgt=max(ywgt,clamp(1.0-abs(r.y)*2.0,0.0,1.0));}}}
 float coverage=max(abs(xcov*xwgt+ycov*ywgt)/max(xwgt+ywgt,1.0/65536.0),min(abs(xcov),abs(ycov)));
 float alpha=clamp(coverage,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}
