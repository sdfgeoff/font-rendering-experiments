#version 330 core
uniform usampler2D u_nodes;
#ifdef MOMENT_QUERY
uniform usampler2D u_moments;
#endif
#ifdef CURVE_RESIDUAL_QUERY
uniform usampler2D u_indices;
uniform sampler2D u_strips;
#endif
in vec2 v_uv;
in vec4 v_color;
flat in uint v_root;
flat in float v_root_coverage;
out vec4 color;
const uint INDEX_MASK=(1u<<21u)-1u;
const uint COVERAGE_MASK=(1u<<10u)-1u;
const uint LEAF_BIT=1u<<31u;
uvec4 loadNode(uint index){uint width=uint(textureSize(u_nodes,0).x);return texelFetch(u_nodes,ivec2(index%width,index/width),0);}
#ifdef MOMENT_QUERY
uvec4 loadMoments(uint index){uint width=uint(textureSize(u_moments,0).x);return texelFetch(u_moments,ivec2(index%width,index/width),0);}
#endif
#ifdef CURVE_RESIDUAL_QUERY
uint loadIndex(uint index){uint width=uint(textureSize(u_indices,0).x);return texelFetch(u_indices,ivec2(index%width,index/width),0).r;}
vec4 loadStrip(uint index){uint width=uint(textureSize(u_strips,0).x);return texelFetch(u_strips,ivec2(index%width,index/width),0);}
#endif
uint selectChild(uvec4 node,uint quadrant){return quadrant==0u?node.x:(quadrant==1u?node.y:(quadrant==2u?node.z:node.w));}
float coverageOf(uint code){return float((code>>21u)&COVERAGE_MASK)/float(COVERAGE_MASK);}
float treeCell(vec2 uv,int targetDepth){
    if(any(lessThan(uv,vec2(0.0)))||any(greaterThanEqual(uv,vec2(1.0))))return 0.0;
    if(targetDepth<=0)return v_root_coverage;
    uint nodeIndex=v_root;vec2 p=uv;
    for(int depth=0;depth<8;depth++){
        uvec2 quadrantBits=uvec2(p.x>=0.5?1u:0u,p.y>=0.5?1u:0u);
        uint code=selectChild(loadNode(nodeIndex),quadrantBits.x+2u*quadrantBits.y);
        float coverage=coverageOf(code);
        if(depth+1>=targetDepth||(code&LEAF_BIT)!=0u)return coverage;
        nodeIndex=code&INDEX_MASK;p=fract(p*2.0);
    }
    return 0.0;
}
float filteredLevel(vec2 uv,int level){
    float scale=exp2(float(level));vec2 coordinate=uv*scale-vec2(0.5),base=floor(coordinate),f=fract(coordinate);
    float a=treeCell((base+vec2(0.5,0.5))/scale,level);
    float b=treeCell((base+vec2(1.5,0.5))/scale,level);
    float c=treeCell((base+vec2(0.5,1.5))/scale,level);
    float d=treeCell((base+vec2(1.5,1.5))/scale,level);
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}
#ifdef SPLINE_QUERY
float tentPrimitive(float x){
    if(x<=-1.0)return 0.0;
    if(x<0.0){float u=x+1.0;return 0.5*u*u;}
    if(x<1.0){float u=1.0-x;return 1.0-0.5*u*u;}
    return 1.0;
}
float tentWeight(float lo,float hi,float center){
    return (tentPrimitive(hi-center)-tentPrimitive(lo-center))/max(hi-lo,1e-8);
}
float splineLevel(vec2 uv,vec2 footprint,int level){
    float scale=exp2(float(level));
    vec2 lo=(uv-0.5*footprint)*scale,hi=(uv+0.5*footprint)*scale;
    ivec2 first=ivec2(floor(lo-vec2(0.5)));
    float sum=0.0;
    for(int y=0;y<4;y++){
        float centerY=float(first.y+y)+0.5,wy=tentWeight(lo.y,hi.y,centerY);
        for(int x=0;x<4;x++){
            float centerX=float(first.x+x)+0.5,wx=tentWeight(lo.x,hi.x,centerX);
            vec2 cell=vec2(centerX,centerY)/scale;
            sum+=treeCell(cell,level)*wx*wy;
        }
    }
    return clamp(sum,0.0,1.0);
}
float splineFiltered(vec2 uv,vec2 footprint){
    float level=clamp(-log2(max(max(footprint.x,footprint.y),1e-8)),0.0,8.0);
    int coarse=int(floor(level)),fine=min(coarse+1,8);
    float coarseValue=splineLevel(uv,footprint,coarse);
    if(coarse==fine)return coarseValue;
    return mix(coarseValue,splineLevel(uv,footprint,fine),fract(level));
}
#endif
float intersectionArea(vec4 a,vec4 b){
    vec2 extent=max(min(a.zw,b.zw)-max(a.xy,b.xy),vec2(0.0));return extent.x*extent.y;
}
#ifdef CURVE_RESIDUAL_QUERY
vec2 curvePoint(vec4 q0,vec4 q1,float t){vec2 a=q0.xy,c=q1.xy;if(q1.z<0.5)return mix(a,c,t);return mix(mix(a,q0.zw,t),mix(q0.zw,c,t),t);}
float curveTAtY(vec4 q0,vec4 q1,float y){
    vec2 a=q0.xy,b=q0.zw,c=q1.xy;if(q1.z<0.5)return clamp((y-a.y)/(c.y-a.y),0.0,1.0);
    float qa=a.y-2.0*b.y+c.y,qb=2.0*(b.y-a.y),qc=a.y-y,t;
    if(abs(qa)<1e-7)t=-qc/qb;else{float root=sqrt(max(qb*qb-4.0*qa*qc,0.0));float t0=(-qb-root)/(2.0*qa),t1=(-qb+root)/(2.0*qa);t=(t0>=-0.0001&&t0<=1.0001)?t0:t1;}
    return clamp(t,0.0,1.0);
}
float curveX(vec4 q0,vec4 q1,float y){return curvePoint(q0,q1,curveTAtY(q0,q1,y)).x;}
float integralXdyAt(vec4 q0,vec4 q1,float t){
    vec2 p0=q0.xy,p2=q1.xy;if(q1.z<0.5){float dx=p2.x-p0.x,dy=p2.y-p0.y;return dy*(p0.x*t+0.5*dx*t*t);}
    vec2 p1=q0.zw;float ax=p0.x-2.0*p1.x+p2.x,bx=2.0*(p1.x-p0.x),ay=p0.y-2.0*p1.y+p2.y,by=2.0*(p1.y-p0.y);
    float c0=p0.x*by,c1=2.0*p0.x*ay+bx*by,c2=2.0*bx*ay+ax*by,c3=2.0*ax*ay,t2=t*t,t3=t2*t,t4=t2*t2;
    return c0*t+0.5*c1*t2+(c2/3.0)*t3+0.25*c3*t4;
}
float integralXdy(vec4 q0,vec4 q1,float y0,float y1){float t0=curveTAtY(q0,q1,y0),t1=curveTAtY(q0,q1,y1);return integralXdyAt(q0,q1,t1)-integralXdyAt(q0,q1,t0);}
void addCut(float y,float y0,float y1,inout float cuts[10],inout int count){if(y<=y0+1e-7||y>=y1-1e-7||count>=10)return;for(int i=0;i<count;i++)if(abs(cuts[i]-y)<1e-7)return;cuts[count++]=y;}
void addXRoots(vec4 q0,vec4 q1,float edge,float y0,float y1,inout float cuts[10],inout int count){
    vec2 p0=q0.xy,p1=q0.zw,p2=q1.xy;if(q1.z<0.5){float d=p2.x-p0.x;if(abs(d)>1e-7){float t=(edge-p0.x)/d;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float a=p0.x-2.0*p1.x+p2.x,b=2.0*(p1.x-p0.x),c=p0.x-edge;if(abs(a)<1e-7){if(abs(b)>1e-7){float t=-c/b;if(t>0.0&&t<1.0)addCut(curvePoint(q0,q1,t).y,y0,y1,cuts,count);}return;}
    float d=b*b-4.0*a*c;if(d<0.0)return;float root=sqrt(d),t0=(-b-root)/(2.0*a),t1=(-b+root)/(2.0*a);if(t0>0.0&&t0<1.0)addCut(curvePoint(q0,q1,t0).y,y0,y1,cuts,count);if(t1>0.0&&t1<1.0)addCut(curvePoint(q0,q1,t1).y,y0,y1,cuts,count);
}
float clampedCurveIntegral(vec4 q0,vec4 q1,float y0,float y1,float x0,float x1){float x=curveX(q0,q1,0.5*(y0+y1));if(x<=x0)return x0*(y1-y0);if(x>=x1)return x1*(y1-y0);return integralXdy(q0,q1,y0,y1);}
float stripArea(vec4 l0,vec4 l1,vec4 r0,vec4 r1,float y0,float y1,float x0,float x1){
    float cuts[10];int count=2;cuts[0]=y0;cuts[1]=y1;addXRoots(l0,l1,x0,y0,y1,cuts,count);addXRoots(l0,l1,x1,y0,y1,cuts,count);addXRoots(r0,r1,x0,y0,y1,cuts,count);addXRoots(r0,r1,x1,y0,y1,cuts,count);
    for(int i=1;i<10;i++){if(i>=count)break;float value=cuts[i];int j=i-1;for(;j>=0;j--){if(cuts[j]<=value)break;cuts[j+1]=cuts[j];}cuts[j+1]=value;}
    float area=0.0;for(int i=0;i<9;i++){if(i+1>=count)break;float ya=cuts[i],yb=cuts[i+1],ym=0.5*(ya+yb);vec4 left0=l0,left1=l1,right0=r0,right1=r1;if(curveX(left0,left1,ym)>curveX(right0,right1,ym)){left0=r0;left1=r1;right0=l0;right1=l1;}area+=max(clampedCurveIntegral(right0,right1,ya,yb,x0,x1)-clampedCurveIntegral(left0,left1,ya,yb,x0,x1),0.0);}return area;
}
float exactLeafArea(vec4 query,uint packedMeta){
    uint start=packedMeta&((1u<<22u)-1u),count=packedMeta>>22u;float area=0.0;
    for(uint i=0u;i<count;i++){uint base=loadIndex(start+i)*5u;vec4 bounds=loadStrip(base+4u);float y0=max(query.y,bounds.x),y1=min(query.w,bounds.y);if(y0>=y1||query.z<=bounds.z||query.x>=bounds.w)continue;area+=stripArea(loadStrip(base),loadStrip(base+1u),loadStrip(base+2u),loadStrip(base+3u),y0,y1,query.x,query.z);}
    return area;
}
#endif
float residualArea(vec4 query,vec4 bounds,float coverage,uint packedCentroid){
    vec2 extent=bounds.zw-bounds.xy;
    vec2 lo=clamp((query.xy-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 hi=clamp((query.zw-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 span=max(hi-lo,vec2(0.0));float normalizedArea=span.x*span.y;
#ifdef MOMENT_QUERY
    vec2 centerOfEnergy=vec2(float(packedCentroid&65535u),float(packedCentroid>>16u))/65535.0;
    vec2 slope=12.0*coverage*(centerOfEnergy-vec2(0.5));
    vec2 centeredIntegral=0.5*(hi*hi-lo*lo)-0.5*span;
    float estimate=coverage*normalizedArea+slope.x*centeredIntegral.x*span.y+slope.y*centeredIntegral.y*span.x;
    return clamp(estimate,0.0,normalizedArea)*extent.x*extent.y;
#else
    return coverage*normalizedArea*extent.x*extent.y;
#endif
}
float integratedTree(vec2 center,vec2 footprint){
    vec4 query=vec4(center-0.5*footprint,center+0.5*footprint);
    float queryArea=max(footprint.x*footprint.y,1e-12),sum=0.0;
    uint nodeStack[32];vec4 boundsStack[32];int stackSize=1;
    nodeStack[0]=v_root;boundsStack[0]=vec4(0.0,0.0,1.0,1.0);
    for(int visit=0;visit<96;visit++){
        if(stackSize<=0)break;
        stackSize--;uint nodeIndex=nodeStack[stackSize];vec4 bounds=boundsStack[stackSize];
        vec2 middle=0.5*(bounds.xy+bounds.zw);uvec4 node=loadNode(nodeIndex);
#ifdef MOMENT_QUERY
        uvec4 moments=loadMoments(nodeIndex);
#endif
        for(int quadrant=0;quadrant<4;quadrant++){
            bool right=(quadrant&1)!=0,top=(quadrant&2)!=0;
            vec4 childBounds=vec4(right?middle.x:bounds.x,top?middle.y:bounds.y,right?bounds.z:middle.x,top?bounds.w:middle.y);
            float overlap=intersectionArea(query,childBounds);if(overlap<=0.0)continue;
            uint code=selectChild(node,uint(quadrant));float coverage=coverageOf(code);
            vec2 childExtent=childBounds.zw-childBounds.xy;float childArea=childExtent.x*childExtent.y;
            bool contained=overlap>=childArea-1e-10,leaf=(code&LEAF_BIT)!=0u;
            uint encodedMoment=0u;
#ifdef MOMENT_QUERY
            encodedMoment=selectChild(moments,uint(quadrant));
#endif
            uint encodedResidual=0u;
#ifdef CURVE_RESIDUAL_QUERY
            if(leaf&&(code&INDEX_MASK)!=0u)encodedResidual=loadIndex((code&INDEX_MASK)-1u);
#endif
            bool subpixel=all(lessThanEqual(childExtent,footprint*0.5));
            if(contained)sum+=coverage*overlap;
#ifdef CURVE_RESIDUAL_QUERY
            else if(subpixel)sum+=residualArea(query,childBounds,coverage,encodedMoment);
            else if(leaf&&encodedResidual!=0u)sum+=exactLeafArea(vec4(max(query.xy,childBounds.xy),min(query.zw,childBounds.zw)),encodedResidual);
            else if(leaf||stackSize>=31||visit>=95)sum+=residualArea(query,childBounds,coverage,encodedMoment);
#else
            else if(leaf||subpixel||stackSize>=31||visit>=95)sum+=residualArea(query,childBounds,coverage,encodedMoment);
#endif
            else{nodeStack[stackSize]=code&INDEX_MASK;boundsStack[stackSize]=childBounds;stackSize++;}
        }
    }
    return clamp(sum/queryArea,0.0,1.0);
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
#ifdef SPLINE_QUERY
    float alpha=splineFiltered(v_uv,footprint)*v_color.a;
#elif defined(INTEGRATED_QUERY) || defined(MOMENT_QUERY) || defined(CURVE_RESIDUAL_QUERY)
    float alpha=integratedTree(v_uv,footprint)*v_color.a;
#else
    float level=clamp(-log2(max(max(footprint.x,footprint.y),1e-8))+1.0,0.0,8.0);
    int coarse=int(floor(level)),fine=min(coarse+1,8);
    float alpha=mix(filteredLevel(v_uv,coarse),filteredLevel(v_uv,fine),fract(level))*v_color.a;
#endif
    color=vec4(v_color.rgb*alpha,alpha);
}
