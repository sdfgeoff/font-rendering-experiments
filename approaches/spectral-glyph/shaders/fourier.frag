#version 330 core
uniform sampler2D u_coefficients;
in vec2 v_uv;
in vec4 v_color;
flat in int v_row;
out vec4 color;
const int MAX_FREQUENCY=6;
const int MODE_COUNT=84;
const float PI=3.14159265358979323846;
float sincPi(float x){
    float a=PI*x;
    return abs(a)<1e-5?1.0:sin(a)/a;
}
ivec2 frequency(int index){
    if(index<MAX_FREQUENCY)return ivec2(index+1,0);
    int value=index-MAX_FREQUENCY;
    return ivec2(value%(2*MAX_FREQUENCY+1)-MAX_FREQUENCY,value/(2*MAX_FREQUENCY+1)+1);
}
void main(){
    vec2 dx=dFdx(v_uv),dy=dFdy(v_uv);
    float alpha=texelFetch(u_coefficients,ivec2(0,v_row),0).x;
    for(int index=0;index<MODE_COUNT;index++){
        vec2 wave=vec2(frequency(index));
        vec2 coefficient=texelFetch(u_coefficients,ivec2(index+1,v_row),0).xy;
        float footprint=sincPi(dot(wave,dx))*sincPi(dot(wave,dy));
        float phase=2.0*PI*dot(wave,v_uv);
        alpha+=2.0*footprint*(coefficient.x*cos(phase)-coefficient.y*sin(phase));
    }
    alpha=clamp(alpha,0.0,1.0)*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}
