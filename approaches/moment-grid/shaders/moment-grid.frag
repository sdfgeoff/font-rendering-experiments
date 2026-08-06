#version 330 core
#ifdef PACKED_FULL_MOMENT
uniform usampler2DArray u_packed_grid;
#else
uniform sampler2DArray u_grid;
#endif
#if defined(FULL_SECOND_MOMENT) || defined(CUBIC_MOMENT)
uniform sampler2DArray u_second;
#endif
#ifdef CUBIC_MOMENT
uniform sampler2DArray u_third;
#endif
in vec2 v_uv;
in vec4 v_color;
flat in int v_layer;
out vec4 color;
float projectedCdf(float z,vec2 coefficient){
    float a=max(coefficient.x,coefficient.y),b=min(coefficient.x,coefficient.y);
    if(a<1e-8)return float(z>=0.0);
    if(b<1e-8)return clamp(z/a+0.5,0.0,1.0);
    float edge=b/(2.0*a),limit=0.5*(a+b);
    if(z<=-limit)return 0.0;if(z>=limit)return 1.0;
    if(z< -0.5*(a-b)){float q=z+limit;return q*q/(2.0*a*b);}
    if(z> 0.5*(a-b)){float q=limit-z;return 1.0-q*q/(2.0*a*b);}
    return clamp(z/a+0.5,edge,1.0-edge);
}
float projectedInverse(float coverage,vec2 coefficient){
    float a=max(coefficient.x,coefficient.y),b=min(coefficient.x,coefficient.y);
    if(a<1e-8)return 0.0;if(b<1e-8)return a*(coverage-0.5);
    float edge=b/(2.0*a),limit=0.5*(a+b);
    if(coverage<edge)return -limit+sqrt(max(2.0*a*b*coverage,0.0));
    if(coverage>1.0-edge)return limit-sqrt(max(2.0*a*b*(1.0-coverage),0.0));
    return a*(coverage-0.5);
}
float halfPlaneResidual(vec2 lo,vec2 hi,vec4 moments){
    vec2 span=max(hi-lo,vec2(0.0));float area=span.x*span.y;
    if(moments.x<=0.0)return 0.0;if(moments.x>=1.0)return area;
    vec2 direction=moments.yz-vec2(0.5);
    if(length(direction)<1.0/255.0)return moments.x*area;
    vec2 normal=-normalize(direction);
    float threshold=projectedInverse(moments.x,abs(normal));
    vec2 center=0.5*(lo+hi);
    float localThreshold=threshold-dot(normal,center-vec2(0.5));
    return projectedCdf(localThreshold,abs(normal*span))*area;
}
float intersectionMoment(vec4 query,ivec2 cell,int dimension,int level){
    if(any(lessThan(cell,ivec2(0)))||any(greaterThanEqual(cell,ivec2(dimension))))return 0.0;
    vec4 bounds=vec4(vec2(cell)/float(dimension),vec2(cell+ivec2(1))/float(dimension));
    vec2 extent=bounds.zw-bounds.xy;
    vec2 lo=clamp((query.xy-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 hi=clamp((query.zw-bounds.xy)/extent,vec2(0.0),vec2(1.0));
    vec2 span=max(hi-lo,vec2(0.0));float area=span.x*span.y;
    if(area<=0.0)return 0.0;
#ifdef PACKED_FULL_MOMENT
    uvec3 packedValues=texelFetch(u_packed_grid,ivec3(cell,v_layer),level).rgb;
    vec4 moments=vec4(float(packedValues.x&255u),float((packedValues.x>>8)&255u),float(packedValues.y&255u),0.0)/255.0;
    vec3 second=vec3(0.25*float((packedValues.y>>8)&255u)/255.0,0.25*float(packedValues.z&255u)/255.0,0.5*float((packedValues.z>>8)&255u)/255.0-0.25);
#else
    vec4 moments=texelFetch(u_grid,ivec3(cell,v_layer),level);
#endif
#ifdef EDGE_RECONSTRUCTION
    return halfPlaneResidual(lo,hi,moments)*extent.x*extent.y;
#else
    vec2 slope=12.0*moments.x*(moments.yz-vec2(0.5));
    vec2 centeredIntegral=0.5*(hi*hi-lo*lo)-0.5*span;
    float estimate=moments.x*area+slope.x*centeredIntegral.x*span.y+slope.y*centeredIntegral.y*span.x;
#ifdef SECOND_MOMENT
    vec2 centeredLo=lo-vec2(0.5),centeredHi=hi-vec2(0.5);
    vec2 secondIntegral=(centeredHi*centeredHi*centeredHi-centeredLo*centeredLo*centeredLo)/3.0;
    float radialIntegral=secondIntegral.x*span.y+secondIntegral.y*span.x-area/6.0;
    float curvature=90.0*(0.5*moments.w-moments.x/6.0);
    estimate+=curvature*radialIntegral;
#endif
#if defined(FULL_SECOND_MOMENT) || defined(PACKED_FULL_MOMENT) || defined(CUBIC_MOMENT)
#if defined(FULL_SECOND_MOMENT) || defined(CUBIC_MOMENT)
    vec3 encodedSecond=texelFetch(u_second,ivec3(cell,v_layer),level).rgb;
    vec3 second=vec3(0.25*encodedSecond.xy,0.5*encodedSecond.z-0.25);
#endif
    vec2 centeredLo=lo-vec2(0.5),centeredHi=hi-vec2(0.5);
    vec2 secondIntegral=(centeredHi*centeredHi*centeredHi-centeredLo*centeredLo*centeredLo)/3.0;
    vec2 quadraticIntegral=vec2(secondIntegral.x*span.y,secondIntegral.y*span.x)-area/12.0;
    vec2 curvature=180.0*(second.xy-vec2(moments.x/12.0));
    float crossCurvature=144.0*second.z;
    estimate+=dot(curvature,quadraticIntegral)+crossCurvature*centeredIntegral.x*centeredIntegral.y;
#endif
#ifdef CUBIC_MOMENT
    vec4 third=0.25*texelFetch(u_third,ivec3(cell,v_layer),level)-vec4(0.125);
    vec2 first=moments.x*(moments.yz-vec2(0.5));
    vec2 fourthIntegral=(centeredHi*centeredHi*centeredHi*centeredHi-centeredLo*centeredLo*centeredLo*centeredLo)/4.0;
    vec2 legendre3Integral=fourthIntegral-0.15*centeredIntegral;
    vec2 legendre2Integral=secondIntegral-span/12.0;
    vec2 cubic=2800.0*(third.xy-0.15*first);
    vec2 mixed=2160.0*(third.zw-vec2(first.y,first.x)/12.0);
    estimate+=cubic.x*legendre3Integral.x*span.y+cubic.y*legendre3Integral.y*span.x;
    estimate+=mixed.x*legendre2Integral.x*centeredIntegral.y+mixed.y*centeredIntegral.x*legendre2Integral.y;
#endif
    return clamp(estimate,0.0,area)*extent.x*extent.y;
#endif
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
    float maximum=max(footprint.x,footprint.y);
    int level=int(clamp(floor(log2(max(maximum*64.0,1.0)))-1.0,0.0,6.0));
    int dimension=64>>level;vec4 query=vec4(v_uv-0.5*footprint,v_uv+0.5*footprint);
    ivec2 first=ivec2(floor(query.xy*float(dimension)));float sum=0.0;
    for(int y=0;y<5;y++)for(int x=0;x<5;x++)sum+=intersectionMoment(query,first+ivec2(x,y),dimension,level);
    float alpha=clamp(sum/max(footprint.x*footprint.y,1e-12),0.0,1.0)*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}
