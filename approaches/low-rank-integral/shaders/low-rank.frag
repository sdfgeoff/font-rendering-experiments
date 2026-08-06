#version 330 core
uniform sampler2DArray u_low;uniform sampler2DArray u_high;
in vec2 v_uv;in vec4 v_color;flat in int v_layer;out vec4 color;
vec4 prefix(sampler2DArray source,float coordinate,float axis){
    float s=(clamp(coordinate,0.0,1.0)*64.0+0.5)/65.0;
    return texture(source,vec3(s,axis,v_layer));
}
void main(){
    vec2 extent=abs(dFdx(v_uv))+abs(dFdy(v_uv));
    vec2 lo=v_uv-0.5*extent,hi=v_uv+0.5*extent;
    vec4 lx=prefix(u_low,hi.x,0.25)-prefix(u_low,lo.x,0.25);
    vec4 ly=prefix(u_low,hi.y,0.75)-prefix(u_low,lo.y,0.75);
    vec4 hx=prefix(u_high,hi.x,0.25)-prefix(u_high,lo.x,0.25);
    vec4 hy=prefix(u_high,hi.y,0.75)-prefix(u_high,lo.y,0.75);
    float alpha=clamp((dot(lx,ly)+dot(hx,hy))/max(extent.x*extent.y,1e-12),0.0,1.0)*v_color.a;
    color=vec4(v_color.rgb*alpha,alpha);
}
