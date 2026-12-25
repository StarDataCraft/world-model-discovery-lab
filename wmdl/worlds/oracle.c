/* EVALUATOR-ONLY. True noiseless laws, used for the oracle upper bound and never loaded by the agent package. */
#include <math.h>
/* c: gain,theta,drag,qdrag,wx,wy, fx,fy,cx,cy,width, rest, dt, delay */
void phys_true(const void*ctx,const double*z,const double*a,double*zn,double*r){
  const double*c=ctx; int d=(int)c[13]; const double*u=d==0?a:z+4+2*(d-1); double ct=cos(c[1]),st=sin(c[1]);
  double sp=sqrt(z[2]*z[2]+z[3]*z[3]),dx=z[0]-c[8],dy=z[1]-c[9],g=exp(-(dx*dx+dy*dy)/(2*c[10]*c[10]));
  double ax=c[0]*(ct*u[0]-st*u[1])-c[2]*z[2]-c[3]*sp*z[2]+c[4]+c[6]*g, ay=c[0]*(st*u[0]+ct*u[1])-c[2]*z[3]-c[3]*sp*z[3]+c[5]+c[7]*g;
  double v[2]={z[2]+c[12]*ax,z[3]+c[12]*ay}; for(int i=0;i<2;i++){double x=z[i]+c[12]*v[i],w=v[i];if(x>1){x=1;w=-c[11]*w;}else if(x<-1){x=-1;w=-c[11]*w;}zn[i]=x;zn[2+i]=w;}
  zn[8]=z[6];zn[9]=z[7];zn[6]=z[4];zn[7]=z[5];zn[4]=a[0];zn[5]=a[1];*r=0; }
/* z=[R*3,D*3]; c: r3,K3,A3,q3,mig,rho,s,cost */
void eco_true(const void*ctx,const double*z,const double*a,double*zn,double*rw){
  const double*c=ctx; double m=(z[0]+z[1]+z[2])/3,y=0;
  for(int i=0;i<3;i++){ double R=z[i],K=c[3+i],A=c[6+i],h=c[9+i]*a[i]*R,D=z[3+i]; double g=c[i]*R*(1-R/K)*(R-A)/(K-A); if(g>0)g*=fmax(0,1-D);
    double n=R+g-h+c[12]*(m-R); zn[i]=n<0?0:n; zn[3+i]=c[13]*D+c[14]*a[i]; y+=h-c[15]*a[i]; } *rw=y; }
