#version 330 core
uniform sampler2D u_strips;
#ifdef INTERVAL_INDEX
uniform sampler2D u_intervals;
#endif
in vec2 v_font_pos;
in vec4 v_color;
flat in int v_strip_start;
flat in int v_strip_count;
flat in int v_interval_base;
flat in vec2 v_y_bounds;
flat in float v_affine;
out vec4 color;
vec4 loadTexel(int n){int width=textureSize(u_strips,0).x;return texelFetch(u_strips,ivec2(n%width,n/width),0);}
#ifdef INTERVAL_INDEX
float loadInterval(int n){int width=textureSize(u_intervals,0).x;return texelFetch(u_intervals,ivec2(n%width,n/width),0).r;}
ivec2 intervalRange(float centerY,float footprintHeight){
    float extent=max(v_y_bounds.y-v_y_bounds.x,1e-6);
    float span=max(footprintHeight/extent,1e-9);
    int level=int(clamp(floor(log2(1.0/span)),0.0,5.0));
    int bins=1<<level;
    int bin=int(clamp(floor((centerY-v_y_bounds.x)/extent*float(bins)),0.0,float(bins-1)));
    int node=bins-1+bin;
    return ivec2(loadInterval(v_interval_base+node*2)+0.5,loadInterval(v_interval_base+node*2+1)+0.5);
}
#endif
vec2 curvePoint(vec4 q0,vec4 q1,float t){
    vec2 a=q0.xy,c=q1.xy;
    if(q1.z<0.5)return mix(a,c,t);
    return mix(mix(a,q0.zw,t),mix(q0.zw,c,t),t);
}
float curveTAtY(vec4 q0,vec4 q1,float y){
    vec2 a=q0.xy,b=q0.zw,c=q1.xy;
    if(q1.z<0.5)return clamp((y-a.y)/(c.y-a.y),0.0,1.0);
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y,t;
    if(abs(qa)<1e-7)t=-qc/qb;
    else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}
    return clamp(t,0.0,1.0);
}
float curveX(vec4 q0,vec4 q1,float y){return curvePoint(q0,q1,curveTAtY(q0,q1,y)).x;}
float integralXdyAt(vec4 q0,vec4 q1,float t){
    vec2 p0=q0.xy,p2=q1.xy;
    if(q1.z<0.5){float dx=p2.x-p0.x,dy=p2.y-p0.y;return dy*(p0.x*t+0.5*dx*t*t);}
    vec2 p1=q0.zw;
    float ax=p0.x-2.0*p1.x+p2.x,bx=2.0*(p1.x-p0.x);
    float ay=p0.y-2.0*p1.y+p2.y,by=2.0*(p1.y-p0.y);
    float c0=p0.x*by;
    float c1=2.0*p0.x*ay+bx*by;
    float c2=2.0*bx*ay+ax*by;
    float c3=2.0*ax*ay;
    float t2=t*t,t3=t2*t,t4=t2*t2;
    return c0*t+0.5*c1*t2+(c2/3.0)*t3+0.25*c3*t4;
}
float integralXdy(vec4 q0,vec4 q1,float y0,float y1){
    float t0=curveTAtY(q0,q1,y0),t1=curveTAtY(q0,q1,y1);
    return integralXdyAt(q0,q1,t1)-integralXdyAt(q0,q1,t0);
}
void addCut(float y,float y0,float y1,inout float cuts[10],inout int count){
    if(y<=y0+1e-5||y>=y1-1e-5||count>=10)return;
    for(int i=0;i<count;i++)if(abs(cuts[i]-y)<1e-4)return;
    cuts[count++]=y;
}
void addXRoots(vec4 q0,vec4 q1,float edge,float y0,float y1,inout float cuts[10],inout int count){
    vec2 p0=q0.xy,p1=q0.zw,p2=q1.xy;
    if(q1.z<0.5){
        float denominator=p2.x-p0.x;
        if(abs(denominator)>1e-7){float t=(edge-p0.x)/denominator;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}
        return;
    }
    float a=p0.x-2.0*p1.x+p2.x,b=2.0*(p1.x-p0.x),c=p0.x-edge;
    if(abs(a)<1e-7){if(abs(b)>1e-7){float t=-c/b;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float discriminant=b*b-4.0*a*c;
    if(discriminant<0.0)return;
    float root=sqrt(discriminant),t0=(-b-root)/(2.0*a),t1=(-b+root)/(2.0*a);
    if(t0>0.0&&t0<1.0)addCut(curvePoint(q0,q1,t0).y,y0,y1,cuts,count);
    if(t1>0.0&&t1<1.0)addCut(curvePoint(q0,q1,t1).y,y0,y1,cuts,count);
}
float clampedCurveIntegral(vec4 q0,vec4 q1,float y0,float y1,float x0,float x1){
    float x=curveX(q0,q1,0.5*(y0+y1));
    if(x<=x0)return x0*(y1-y0);
    if(x>=x1)return x1*(y1-y0);
    return integralXdy(q0,q1,y0,y1);
}
float stripArea(vec4 l0,vec4 l1,vec4 r0,vec4 r1,float y0,float y1,float x0,float x1){
    float cuts[10];int count=2;cuts[0]=y0;cuts[1]=y1;
    addXRoots(l0,l1,x0,y0,y1,cuts,count);addXRoots(l0,l1,x1,y0,y1,cuts,count);
    addXRoots(r0,r1,x0,y0,y1,cuts,count);addXRoots(r0,r1,x1,y0,y1,cuts,count);
    for(int i=1;i<10;i++){if(i>=count)break;float value=cuts[i];int j=i-1;for(;j>=0;j--){if(cuts[j]<=value)break;cuts[j+1]=cuts[j];}cuts[j+1]=value;}
    float area=0.0;
    for(int i=0;i<9;i++){if(i+1>=count)break;float ya=cuts[i],yb=cuts[i+1],ym=0.5*(ya+yb);
        vec4 left0=l0,left1=l1,right0=r0,right1=r1;
        if(curveX(left0,left1,ym)>curveX(right0,right1,ym)){left0=r0;left1=r1;right0=l0;right1=l1;}
        float left=clampedCurveIntegral(left0,left1,ya,yb,x0,x1);
        float right=clampedCurveIntegral(right0,right1,ya,yb,x0,x1);
        area+=max(right-left,0.0);
    }
    return area;
}
#ifndef BOX_ONLY
vec2 edgeLine(vec2 a,vec2 b){float m=(b.x-a.x)/(b.y-a.y);return vec2(m,a.x-m*a.y);}
float lineX(vec2 line,float y){return line.x*y+line.y;}
float lineIntegral(vec2 line,float y0,float y1){return 0.5*line.x*(y1*y1-y0*y0)+line.y*(y1-y0);}
void pixelLines(vec2 c0,vec2 c1,vec2 c2,vec2 c3,float y,out vec2 left,out vec2 right){
    vec2 corners[4]=vec2[4](c0,c1,c2,c3);float leftX=1e30,rightX=-1e30;left=vec2(0);right=vec2(0);
    for(int i=0;i<4;i++){vec2 a=corners[i],b=corners[(i+1)%4];if((a.y>y)==(b.y>y))continue;vec2 line=edgeLine(a,b);float x=lineX(line,y);
        if(x<leftX){leftX=x;left=line;}if(x>rightX){rightX=x;right=line;}
    }
}
void addLineRoots(vec4 q0,vec4 q1,vec2 line,float y0,float y1,inout float cuts[10],inout int count){
    vec2 p0=q0.xy,p1=q0.zw,p2=q1.xy;
    float z0=p0.x-line.x*p0.y-line.y,z2=p2.x-line.x*p2.y-line.y;
    if(q1.z<0.5){float denominator=z2-z0;if(abs(denominator)>1e-7){float t=-z0/denominator;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float z1=p1.x-line.x*p1.y-line.y,a=z0-2.0*z1+z2,b=2.0*(z1-z0),c=z0;
    if(abs(a)<1e-7){if(abs(b)>1e-7){float t=-c/b;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float discriminant=b*b-4.0*a*c;if(discriminant<0.0)return;float root=sqrt(discriminant),t0=(-b-root)/(2.0*a),t1=(-b+root)/(2.0*a);
    if(t0>0.0&&t0<1.0)addCut(curvePoint(q0,q1,t0).y,y0,y1,cuts,count);if(t1>0.0&&t1<1.0)addCut(curvePoint(q0,q1,t1).y,y0,y1,cuts,count);
}
float clampedSlantedIntegral(vec4 q0,vec4 q1,float y0,float y1,vec2 left,vec2 right){
    float y=0.5*(y0+y1),x=curveX(q0,q1,y);if(x<=lineX(left,y))return lineIntegral(left,y0,y1);if(x>=lineX(right,y))return lineIntegral(right,y0,y1);return integralXdy(q0,q1,y0,y1);
}
float slantedStripArea(vec4 l0,vec4 l1,vec4 r0,vec4 r1,float y0,float y1,vec2 leftEdge,vec2 rightEdge){
    float cuts[10];int count=2;cuts[0]=y0;cuts[1]=y1;
    addLineRoots(l0,l1,leftEdge,y0,y1,cuts,count);addLineRoots(l0,l1,rightEdge,y0,y1,cuts,count);
    addLineRoots(r0,r1,leftEdge,y0,y1,cuts,count);addLineRoots(r0,r1,rightEdge,y0,y1,cuts,count);
    for(int i=1;i<10;i++){if(i>=count)break;float value=cuts[i];int j=i-1;for(;j>=0;j--){if(cuts[j]<=value)break;cuts[j+1]=cuts[j];}cuts[j+1]=value;}
    float area=0.0;for(int i=0;i<9;i++){if(i+1>=count)break;float ya=cuts[i],yb=cuts[i+1],ym=0.5*(ya+yb);vec4 left0=l0,left1=l1,right0=r0,right1=r1;
        if(curveX(left0,left1,ym)>curveX(right0,right1,ym)){left0=r0;left1=r1;right0=l0;right1=l1;}
        area+=max(clampedSlantedIntegral(right0,right1,ya,yb,leftEdge,rightEdge)-clampedSlantedIntegral(left0,left1,ya,yb,leftEdge,rightEdge),0.0);
    }return area;
}
float affineCoverage(vec2 center,vec2 dx,vec2 dy){
    vec2 c0=center-0.5*dx-0.5*dy,c1=center+0.5*dx-0.5*dy,c2=center+0.5*dx+0.5*dy,c3=center-0.5*dx+0.5*dy;
    float pixelArea=abs(dx.x*dy.y-dx.y*dy.x),area=0.0;
    float pixelMinY=min(min(c0.y,c1.y),min(c2.y,c3.y)),pixelMaxY=max(max(c0.y,c1.y),max(c2.y,c3.y));
    float pixelMinX=min(min(c0.x,c1.x),min(c2.x,c3.x)),pixelMaxX=max(max(c0.x,c1.x),max(c2.x,c3.x));
    int candidateStart=v_strip_start,candidateCount=v_strip_count;
#ifdef INTERVAL_INDEX
    ivec2 candidates=intervalRange(center.y,pixelMaxY-pixelMinY);candidateStart=candidates.x;candidateCount=candidates.y;
#endif
    for(int i=0;i<candidateCount;i++){
#ifdef INTERVAL_INDEX
        int stripIndex=int(loadInterval(candidateStart+i)+0.5);
#else
        int stripIndex=candidateStart+i;
#endif
        int base=stripIndex*5;vec4 bounds=loadTexel(base+4);float y0=max(pixelMinY,bounds.x),y1=min(pixelMaxY,bounds.y);
        if(y0>=y1||pixelMaxX<=bounds.z||pixelMinX>=bounds.w)continue;float bands[10];int bandCount=2;bands[0]=y0;bands[1]=y1;
        addCut(c0.y,y0,y1,bands,bandCount);addCut(c1.y,y0,y1,bands,bandCount);addCut(c2.y,y0,y1,bands,bandCount);addCut(c3.y,y0,y1,bands,bandCount);
        for(int k=1;k<10;k++){if(k>=bandCount)break;float value=bands[k];int j=k-1;for(;j>=0;j--){if(bands[j]<=value)break;bands[j+1]=bands[j];}bands[j+1]=value;}
        vec4 l0=loadTexel(base),l1=loadTexel(base+1),r0=loadTexel(base+2),r1=loadTexel(base+3);
        for(int k=0;k<5;k++){if(k+1>=bandCount)break;float ya=bands[k],yb=bands[k+1];vec2 leftEdge,rightEdge;pixelLines(c0,c1,c2,c3,0.5*(ya+yb),leftEdge,rightEdge);
            area+=slantedStripArea(l0,l1,r0,r1,ya,yb,leftEdge,rightEdge);
        }
    }return clamp(area/max(pixelArea,1e-12),0.0,1.0);
}
#endif
float exactCoverage(vec2 center,vec2 dx,vec2 dy){
    float xRadius=0.5*abs(dx.x),yRadius=0.5*abs(dy.y);
    float x0=center.x-xRadius,x1=center.x+xRadius,y0=center.y-yRadius,y1=center.y+yRadius;
    float area=0.0;
    int candidateStart=v_strip_start,candidateCount=v_strip_count;
#ifdef INTERVAL_INDEX
    ivec2 candidates=intervalRange(center.y,2.0*yRadius);candidateStart=candidates.x;candidateCount=candidates.y;
#endif
    for(int i=0;i<candidateCount;i++){
#ifdef INTERVAL_INDEX
        int stripIndex=int(loadInterval(candidateStart+i)+0.5);
#else
        int stripIndex=candidateStart+i;
#endif
        int base=stripIndex*5;vec4 bounds=loadTexel(base+4);
        float ya=max(y0,bounds.x),yb=min(y1,bounds.y);
        if(ya>=yb||x1<=bounds.z||x0>=bounds.w)continue;
        area+=stripArea(loadTexel(base),loadTexel(base+1),loadTexel(base+2),loadTexel(base+3),ya,yb,x0,x1);
    }
    return clamp(area/max(abs(dx.x*dy.y),1e-12),0.0,1.0);
}
#ifndef BOX_ONLY
float sampledInside(vec2 p){
    float inside=0.0;
    int candidateStart=v_strip_start,candidateCount=v_strip_count;
#ifdef INTERVAL_INDEX
    ivec2 candidates=intervalRange(p.y,0.0);candidateStart=candidates.x;candidateCount=candidates.y;
#endif
    for(int i=0;i<candidateCount;i++){
#ifdef INTERVAL_INDEX
        int stripIndex=int(loadInterval(candidateStart+i)+0.5);
#else
        int stripIndex=candidateStart+i;
#endif
        int base=stripIndex*5;vec4 bounds=loadTexel(base+4);
        if(p.y<bounds.x||p.y>bounds.y||p.x<bounds.z||p.x>bounds.w)continue;
        vec4 l0=loadTexel(base),l1=loadTexel(base+1),r0=loadTexel(base+2),r1=loadTexel(base+3);
        float xl=curveX(l0,l1,p.y),xr=curveX(r0,r1,p.y);if(xl>xr){float swap=xl;xl=xr;xr=swap;}
        inside=max(inside,float(p.x>=xl&&p.x<=xr));
    }
    return inside;
}
#endif
void main(){
    vec2 dx=dFdx(v_font_pos),dy=dFdy(v_font_pos);float alpha=0.0;
#ifdef BOX_ONLY
    alpha=exactCoverage(v_font_pos,dx,dy);
#else
    bool axisAligned=abs(dx.y)<=max(abs(dx.x),1e-6)*1e-4&&abs(dy.x)<=max(abs(dy.y),1e-6)*1e-4;
    if(axisAligned)alpha=exactCoverage(v_font_pos,dx,dy);
    else if(v_affine>0.5)alpha=affineCoverage(v_font_pos,dx,dy);
    else for(int y=0;y<4;y++)for(int x=0;x<4;x++){vec2 offset=(vec2(x,y)+vec2(0.5))/4.0-vec2(0.5);alpha+=sampledInside(v_font_pos+dx*offset.x+dy*offset.y)/16.0;}
#endif
    alpha*=v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}
