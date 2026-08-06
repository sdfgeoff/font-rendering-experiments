#version 330 core
uniform sampler2D u_coefficients;
in vec2 v_uv;
in vec4 v_color;
flat in int v_row;
out vec4 color;
const int DEGREE=17;
void legendre(float x,out float values[19]){
    float t=2.0*x-1.0;values[0]=1.0;values[1]=t;
    for(int n=1;n<=DEGREE;n++)values[n+1]=(float(2*n+1)*t*values[n]-float(n)*values[n-1])/float(n+1);
}
void averagedBasis(float lo,float hi,float fullExtent,out float values[18]){
    float atLo[19],atHi[19];legendre(lo,atLo);legendre(hi,atHi);
    float denominator=max(fullExtent,1e-9);values[0]=(hi-lo)/denominator;
    for(int n=1;n<=DEGREE;n++)values[n]=(atHi[n+1]-atHi[n-1]-atLo[n+1]+atLo[n-1])/(2.0*float(2*n+1)*denominator);
}
void main(){
    vec2 footprint=abs(dFdx(v_uv))+abs(dFdy(v_uv));
    vec2 lo=max(v_uv-0.5*footprint,vec2(0.0)),hi=min(v_uv+0.5*footprint,vec2(1.0));
    float bx[18],by[18];averagedBasis(lo.x,hi.x,footprint.x,bx);averagedBasis(lo.y,hi.y,footprint.y,by);
    float alpha=0.0;int offset=0;
    for(int y=0;y<=DEGREE;y++){
        int count=DEGREE+1-y,groups=(count+3)/4;float horizontal=0.0;
        for(int group=0;group<5;group++){if(group>=groups)break;int base=group*4;
            vec4 weights=vec4(bx[base],base+1<count?bx[base+1]:0.0,base+2<count?bx[base+2]:0.0,base+3<count?bx[base+3]:0.0);
            horizontal+=dot(texelFetch(u_coefficients,ivec2(offset+group,v_row),0),weights);
        }
        alpha+=horizontal*by[y];offset+=groups;
    }
    alpha=clamp(alpha,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);
}
