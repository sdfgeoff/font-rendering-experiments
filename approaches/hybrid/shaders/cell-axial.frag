#version 330 core
uniform sampler2D u_segments,u_cells,u_indices;
flat in int v_cellStart;flat in vec2 v_boundsMin,v_boundsSize;
in vec2 v_point;in vec4 v_color;out vec4 color;const int GRID=4;
vec4 fetchAt(sampler2D t,int i){ivec2 s=textureSize(t,0);return texelFetch(t,ivec2(i%s.x,i/s.x),0);}
float fetchScalar(sampler2D t,int i){vec4 v=fetchAt(t,i/4);return v[i%4];}
float cross2(vec2 a,vec2 b){return a.x*b.y-a.y*b.x;}
int quadraticRoots(float a,float b,float c,out vec2 roots){if(abs(a)<1e-8){if(abs(b)<1e-8)return 0;roots=vec2(-c/b);return 1;}
 float d=b*b-4.0*a*c;if(d<0.0)return 0;float sd=sqrt(max(d,0.0));float q=-0.5*(b+sign(b==0.0?1.0:b)*sd);
 roots=vec2(q/a,abs(q)>1e-12?c/q:(-b+sd)/(2.0*a));return d<1e-8?1:2;}
void pathCross(float t,vec2 p0,vec2 p1,vec2 p2,vec2 center,vec2 path,inout int winding){if(t<0.0||t>=1.0)return;
 vec2 q=mix(mix(p0,p1,t),mix(p1,p2,t),t);float along=dot(q-center,path)/max(dot(path,path),1e-12);
 vec2 tangent=2.0*mix(p1-p0,p2-p1,t);float orientation=cross2(path,tangent);
 if(along>0.0&&along<=1.0&&abs(orientation)>1e-7)winding-=orientation>0.0?1:-1;}
void axialCross(float t,vec2 p0,vec2 p1,vec2 p2,bool horizontal,inout float before,inout float remaining,inout float weight){
 if(t<0.0||t>=1.0)return;vec2 q=mix(mix(p0,p1,t),mix(p1,p2,t),t);vec2 tangent=2.0*mix(p1-p0,p2-p1,t);
 float derivative=horizontal?tangent.y:tangent.x;if(abs(derivative)<1e-7)return;
 float pixelsPerUnit=1.0/max(horizontal?fwidth(v_point.x):fwidth(v_point.y),1e-9);float r=(horizontal?q.x-v_point.x:q.y-v_point.y)*pixelsPerUnit;if(r<=-0.5||r>=0.5)return;
 float delta=horizontal?-sign(tangent.y):sign(tangent.x);if(r<0.0)before+=delta;
 remaining+=delta*(0.5-r);weight=max(weight,1.0-2.0*abs(r));}
void main(){vec2 normalized=clamp((v_point-v_boundsMin)/max(v_boundsSize,vec2(1e-5)),vec2(0),vec2(0.999999));
 ivec2 cellCoord=ivec2(floor(normalized*float(GRID)));int cellIndex=v_cellStart+cellCoord.y*GRID+cellCoord.x;vec4 cell=fetchAt(u_cells,cellIndex);
 int winding=int(round(cell.x));int listStart=int(cell.y+0.5),listCount=int(cell.z+0.5);
 vec2 center=v_boundsMin+(vec2(cellCoord)+0.5)*v_boundsSize/float(GRID);vec2 path=v_point-center;
 float hBefore=0.0,hRemaining=0.0,hWeight=0.0,vBefore=0.0,vRemaining=0.0,vWeight=0.0;
 for(int i=0;i<listCount;i++){int segmentIndex=int(fetchScalar(u_indices,listStart+i)+0.5);vec4 a=fetchAt(u_segments,segmentIndex*2);vec4 b=fetchAt(u_segments,segmentIndex*2+1);
  vec2 p0=a.xy,p1=b.z<0.5?(a.xy+b.xy)*0.5:a.zw,p2=b.xy;vec2 qa=p0-2.0*p1+p2,qb=2.0*(p1-p0),qc=p0-center;vec2 roots;
  int n=quadraticRoots(cross2(qa,path),cross2(qb,path),cross2(qc,path),roots);
  pathCross(roots.x,p0,p1,p2,center,path,winding);if(n>1)pathCross(roots.y,p0,p1,p2,center,path,winding);
  n=quadraticRoots(qa.y,qb.y,p0.y-v_point.y,roots);axialCross(roots.x,p0,p1,p2,true,hBefore,hRemaining,hWeight);if(n>1)axialCross(roots.y,p0,p1,p2,true,hBefore,hRemaining,hWeight);
  n=quadraticRoots(qa.x,qb.x,p0.x-v_point.x,roots);axialCross(roots.x,p0,p1,p2,false,vBefore,vRemaining,vWeight);if(n>1)axialCross(roots.y,p0,p1,p2,false,vBefore,vRemaining,vWeight);}
 float hArea=float(winding)-hBefore+hRemaining;float vArea=float(winding)-vBefore+vRemaining;
 float hc=clamp(abs(hArea),0.0,1.0),vc=clamp(abs(vArea),0.0,1.0);
 float weighted=(hc*hWeight+vc*vWeight)/max(hWeight+vWeight,1.0/65536.0);
 float coverage=max(weighted,min(hc,vc));float alpha=clamp(coverage,0.0,1.0)*v_color.a;color=vec4(v_color.rgb*alpha,alpha);}
