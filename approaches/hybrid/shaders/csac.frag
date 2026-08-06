#version 330 core
uniform sampler2D u_segments,u_cells,u_indices;
flat in int v_cellStart;flat in vec2 v_boundsMin,v_boundsSize;
in vec2 v_point;in vec4 v_color;out vec4 color;const float PI=3.141592653589793;const int GRID=4;
vec4 fetchAt(sampler2D t,int i){ivec2 s=textureSize(t,0);return texelFetch(t,ivec2(i%s.x,i/s.x),0);}
float fetchScalar(sampler2D t,int i){vec4 v=fetchAt(t,i/4);return v[i%4];}
float cross2(vec2 a,vec2 b){return a.x*b.y-a.y*b.x;}
float cbrtSigned(float x){return sign(x)*pow(abs(x),1.0/3.0);}
int quadraticRoots(float a,float b,float c,out vec2 roots){if(abs(a)<1e-8){if(abs(b)<1e-8)return 0;roots=vec2(-c/b);return 1;}
float d=b*b-4.0*a*c;if(d<0.0)return 0;float sd=sqrt(max(d,0.0));float q=-0.5*(b+sign(b==0.0?1.0:b)*sd);roots=vec2(q/a,c/q);return d<1e-8?1:2;}
int cubicRoots(float a,float b,float c,float d,out vec3 roots){if(abs(a)<1e-8){vec2 q;int n=quadraticRoots(b,c,d,q);roots=vec3(q,0);return n;}
b/=a;c/=a;d/=a;float p=c-b*b/3.0;float q=2.0*b*b*b/27.0-b*c/3.0+d;float disc=q*q/4.0+p*p*p/27.0;
if(disc>=0.0){float s=sqrt(disc);roots.x=cbrtSigned(-q/2.0+s)+cbrtSigned(-q/2.0-s)-b/3.0;return 1;}
float r=2.0*sqrt(-p/3.0);float angle=acos(clamp((3.0*q/(2.0*p))*sqrt(-3.0/p),-1.0,1.0))/3.0;
roots=vec3(r*cos(angle),r*cos(angle-2.0*PI/3.0),r*cos(angle-4.0*PI/3.0))-vec3(b/3.0);return 3;}
float lineDistance(vec2 p,vec2 a,vec2 b){vec2 ab=b-a;float t=clamp(dot(p-a,ab)/max(dot(ab,ab),1e-12),0.0,1.0);return length(p-(a+t*ab));}
float quadDistance(vec2 p,vec2 p0,vec2 p1,vec2 p2){vec2 a=p0-2.0*p1+p2,b=2.0*(p1-p0),c=p0-p;vec3 roots;
int n=cubicRoots(2.0*dot(a,a),3.0*dot(a,b),dot(b,b)+2.0*dot(a,c),dot(b,c),roots);float best=min(length(p-p0),length(p-p2));
for(int j=0;j<3;j++){if(j>=n)break;float t=roots[j];if(t>0.0&&t<1.0){vec2 q=(a*t+b)*t+p0;best=min(best,length(p-q));}}return best;}
void pathCross(float t,vec2 p0,vec2 p1,vec2 p2,vec2 center,vec2 path,inout int winding){if(t<0.0||t>=1.0)return;
vec2 q=mix(mix(p0,p1,t),mix(p1,p2,t),t);float along=dot(q-center,path)/max(dot(path,path),1e-12);vec2 tangent=2.0*mix(p1-p0,p2-p1,t);
float orientation=cross2(path,tangent);if(along>0.0&&along<=1.0&&abs(orientation)>1e-7)winding-=orientation>0.0?1:-1;}
void main(){vec2 normalized=clamp((v_point-v_boundsMin)/max(v_boundsSize,vec2(1e-5)),vec2(0),vec2(0.999999));
ivec2 cellCoord=ivec2(floor(normalized*float(GRID)));int cellIndex=v_cellStart+cellCoord.y*GRID+cellCoord.x;vec4 cell=fetchAt(u_cells,cellIndex);
int winding=int(round(cell.x));int listStart=int(cell.y+0.5),listCount=int(cell.z+0.5);vec2 center=v_boundsMin+(vec2(cellCoord)+0.5)*v_boundsSize/float(GRID);
vec2 path=v_point-center;float distanceToEdge=1e30;
for(int i=0;i<listCount;i++){int segmentIndex=int(fetchScalar(u_indices,listStart+i)+0.5);vec4 a=fetchAt(u_segments,segmentIndex*2);vec4 b=fetchAt(u_segments,segmentIndex*2+1);vec2 p0=a.xy,p1=a.zw,p2=b.xy;
if(b.z<0.5){vec2 edge=p2-p0;float denominator=cross2(edge,path);if(abs(denominator)>1e-8){float t=cross2(center-p0,path)/denominator;pathCross(t,p0,(p0+p2)*0.5,p2,center,path,winding);}distanceToEdge=min(distanceToEdge,lineDistance(v_point,p0,p2));}
else{vec2 qa=p0-2.0*p1+p2,qb=2.0*(p1-p0),qc=p0-center;vec2 roots;int n=quadraticRoots(cross2(qa,path),cross2(qb,path),cross2(qc,path),roots);
pathCross(roots.x,p0,p1,p2,center,path,winding);if(n>1)pathCross(roots.y,p0,p1,p2,center,path,winding);distanceToEdge=min(distanceToEdge,quadDistance(v_point,p0,p1,p2));}}
float footprint=max(length(dFdx(v_point))+length(dFdy(v_point)),1e-6);float signedPixels=(winding!=0?1.0:-1.0)*distanceToEdge/footprint;float coverage=clamp(signedPixels+0.5,0.0,1.0);float alpha=coverage*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}
