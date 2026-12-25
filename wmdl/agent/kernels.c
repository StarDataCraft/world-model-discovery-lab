/* Agent-side numerical kernels. Contains NO world parameters: only the agent's
 * feature maps, its learned coefficients, a generic CEM planner and a neural ensemble. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define MAXF 48
#define MAXY 8
#define MAXZ 16
#define MAXA 4
#define MAXH 64
typedef struct {
  int domain;            /* 0 = kinematic body, 1 = stocks */
  int h0, h1, h2;        /* hypothesis switches */
  int F, Y;
  double kappa, rest;    /* learned position gain, learned wall response */
  double W[MAXF*MAXY];
} Bank;
typedef void (*dyn_fn)(const void*, const double*, const double*, double*, double*);
typedef struct { unsigned long long s; } Rng;
static inline double u01(Rng*r){ r->s^=r->s<<13; r->s^=r->s>>7; r->s^=r->s<<17; return (r->s>>11)*(1.0/9007199254740992.0); }
static inline double gauss(Rng*r){ double u=u01(r)+1e-300,v=u01(r); return sqrt(-2*log(u))*cos(6.283185307179586*v); }

/* memory: domain 0 z=[x,y,vx,vy, a(t-1), a(t-2), a(t-3)]; domain 1 z=[R*3, filt(l0)*3, filt(l1)*3, filt(l2)*3] */
static const double LAM[3]={0.70,0.85,0.95};
int z_dim(int domain){ return domain==0?10:12; }
static inline void push_mem(int domain,const double*z,const double*a,double*zn){
  if(domain==0){ zn[8]=z[6];zn[9]=z[7];zn[6]=z[4];zn[7]=z[5];zn[4]=a[0];zn[5]=a[1]; }
  else for(int l=0;l<3;l++)for(int i=0;i<3;i++) zn[3+3*l+i]=LAM[l]*z[3+3*l+i]+(1-LAM[l])*a[i];
}
void push_memory(int domain,const double*z,const double*a,double*zn){ push_mem(domain,z,a,zn); }

int features(const Bank*b,const double*z,const double*a,double*f){
  int k=0;
  if(b->domain==0){
    const double*u = b->h0==0? a : z+4+2*(b->h0-1);
    f[k++]=u[0]; f[k++]=u[1]; f[k++]=z[2]; f[k++]=z[3]; f[k++]=1;
    if(b->h1){ double s=sqrt(z[2]*z[2]+z[3]*z[3]); f[k++]=s*z[2]; f[k++]=s*z[3]; }
    if(b->h2) for(int i=0;i<5;i++)for(int j=0;j<5;j++){ double dx=z[0]-(-1+0.5*i),dy=z[1]-(-1+0.5*j); f[k++]=exp(-(dx*dx+dy*dy)/(2*0.35*0.35)); }
  } else {
    f[k++]=1;
    for(int i=0;i<3;i++){ double R=z[i]; f[k++]=R; f[k++]=R*R; f[k++]=R*a[i]; f[k++]=a[i];
      if(b->h0) f[k++]=R*R*R;
      if(b->h1){ double m=z[3+3*(b->h1-1)+i]; f[k++]=R*m; f[k++]=R*R*m; } }
  }
  return k;
}
void features_batch(const Bank*b,const double*Z,const double*A,int n,int nz,int na,double*out,int F){
  double f[MAXF]; for(int i=0;i<n;i++){ features(b,Z+i*nz,A+i*na,f); memcpy(out+i*F,f,F*sizeof(double)); } }

void bank_step(const void*ctx,const double*z,const double*a,double*zn,double*r){
  const Bank*b=ctx; double f[MAXF],y[MAXY]={0}; int F=features(b,z,a,f);
  for(int i=0;i<F;i++){ const double*w=b->W+i*b->Y; for(int k=0;k<b->Y;k++) y[k]+=f[i]*w[k]; }
  if(b->domain==0){
    for(int d=0;d<2;d++){ double v=z[2+d]+y[d]; if(v>6)v=6; if(v<-6)v=-6; double x=z[d]+b->kappa*v;
      if(x>1){x=1;v=-b->rest*v;} else if(x<-1){x=-1;v=-b->rest*v;} zn[d]=x; zn[2+d]=v; }
    *r=0;
  } else { for(int i=0;i<3;i++){ double R=z[i]+y[i]; zn[i]=R<0?0:(R>2?2:R);} *r=y[3]; }
  push_mem(b->domain,z,a,zn);
}

/* ---------- neural ensemble: M x (in->h->h->out), tanh, Adam ---------- */
typedef struct { int M,I,H,O,domain; double *p; double mi[32],si[32],mo[8],so[8]; } Net;
static int npar(int I,int H,int O){ return (I+1)*H+(H+1)*H+(H+1)*O; }
int net_npar(int I,int H,int O){ return npar(I,H,O); }
static void fwd(const double*p,int I,int H,int O,const double*x,double*h1,double*h2,double*y){
  const double*q=p; for(int j=0;j<H;j++)h1[j]=q[I*H+j];
  for(int i=0;i<I;i++){double v=x[i];const double*w=q+i*H;for(int j=0;j<H;j++)h1[j]+=v*w[j];}
  for(int j=0;j<H;j++)h1[j]=tanh(h1[j]);
  q+=(I+1)*H; for(int j=0;j<H;j++)h2[j]=q[H*H+j];
  for(int i=0;i<H;i++){double v=h1[i];const double*w=q+i*H;for(int j=0;j<H;j++)h2[j]+=v*w[j];}
  for(int j=0;j<H;j++)h2[j]=tanh(h2[j]);
  q+=(H+1)*H; for(int j=0;j<O;j++)y[j]=q[H*O+j];
  for(int i=0;i<H;i++){double v=h2[i];const double*w=q+i*O;for(int j=0;j<O;j++)y[j]+=v*w[j];}
}
void net_train(Net*n,const double*X,const double*Y,int N,int steps,int batch,double lr,double wd,unsigned long long seed){
  int I=n->I,H=n->H,O=n->O,P=npar(I,H,O); double*g=malloc(P*8),*m=calloc(P,8),*v=calloc(P,8); int*boot=malloc(N*sizeof(int));
  double h1[128],h2[128],y[8],d2[128],d1[128];
  for(int k=0;k<n->M;k++){ Rng r={seed*7919+k*104729+1}; for(int i=0;i<20;i++)u01(&r); double*p=n->p+k*P;
    memset(m,0,P*8);memset(v,0,P*8);
    for(int i=0;i<P;i++)p[i]=gauss(&r); 
    for(int i=0;i<(I+1)*H;i++)p[i]*=1.0/sqrt(I); for(int i=(I+1)*H;i<(I+1)*H+(H+1)*H;i++)p[i]*=1.0/sqrt(H); for(int i=(I+1)*H+(H+1)*H;i<P;i++)p[i]*=0.3/sqrt(H);
    for(int i=0;i<N;i++)boot[i]=(int)(u01(&r)*N);
    for(int t=1;t<=steps;t++){ memset(g,0,P*8);
      for(int b=0;b<batch;b++){ int id=boot[(int)(u01(&r)*N)]; const double*x=X+id*I,*yt=Y+id*O; fwd(p,I,H,O,x,h1,h2,y);
        double e[8]; double*g3=g+(I+1)*H+(H+1)*H,*g2=g+(I+1)*H; const double*w3=p+(I+1)*H+(H+1)*H,*w2=p+(I+1)*H;
        for(int o=0;o<O;o++){e[o]=(y[o]-yt[o])/batch; g3[H*O+o]+=e[o];}
        for(int j=0;j<H;j++){double s=0;for(int o=0;o<O;o++){g3[j*O+o]+=h2[j]*e[o];s+=w3[j*O+o]*e[o];}d2[j]=s*(1-h2[j]*h2[j]);}
        for(int j=0;j<H;j++)g2[H*H+j]+=d2[j];
        for(int i=0;i<H;i++){double s=0,hh=h1[i];for(int j=0;j<H;j++){g2[i*H+j]+=hh*d2[j];s+=w2[i*H+j]*d2[j];}d1[i]=s*(1-hh*hh);}
        for(int j=0;j<H;j++)g[I*H+j]+=d1[j];
        for(int i=0;i<I;i++){double xx=x[i];for(int j=0;j<H;j++)g[i*H+j]+=xx*d1[j];} }
      double c1=1-pow(.9,t),c2=1-pow(.999,t),l=lr*(t<steps*0.6?1:(t<steps*0.85?0.3:0.1));
      for(int i=0;i<P;i++){double q=g[i]+wd*p[i];m[i]=.9*m[i]+.1*q;v[i]=.999*v[i]+.001*q*q;p[i]-=l*(m[i]/c1)/(sqrt(v[i]/c2)+1e-8);} } }
  free(g);free(m);free(v);free(boot);
}
/* one-step ensemble prediction of delta-obs, mean and member spread */
void net_predict(const Net*n,const double*X,int N,double*mean,double*sd){
  int P=npar(n->I,n->H,n->O);double x[32],h1[128],h2[128],y[8];
  for(int i=0;i<N;i++){ double s[8]={0},q[8]={0}; for(int j=0;j<n->I;j++)x[j]=(X[i*n->I+j]-n->mi[j])/n->si[j];
    for(int k=0;k<n->M;k++){fwd(n->p+k*P,n->I,n->H,n->O,x,h1,h2,y);for(int o=0;o<n->O;o++){double t=y[o]*n->so[o]+n->mo[o];s[o]+=t;q[o]+=t*t;}}
    for(int o=0;o<n->O;o++){double mm=s[o]/n->M;mean[i*n->O+o]=mm;double vv=q[o]/n->M-mm*mm;sd[i*n->O+o]=sqrt(vv>0?vv:0);} } }
void net_step(const void*ctx,const double*z,const double*a,double*zn,double*r){
  const Net*n=ctx; double x[32],m[8],s[8]; memcpy(x,z,10*8); x[10]=a[0];x[11]=a[1]; net_predict(n,x,1,m,s);
  for(int d=0;d<4;d++)zn[d]=z[d]+m[d]; for(int d=0;d<2;d++){if(zn[d]>1)zn[d]=1;if(zn[d]<-1)zn[d]=-1;} for(int d=2;d<4;d++){if(zn[d]>6)zn[d]=6;if(zn[d]<-6)zn[d]=-6;}
  push_mem(0,z,a,zn); *r=0; }

/* ---------- open-loop rollout ---------- */
void rollout(dyn_fn f,const void*ctx,int nz,int na,const double*z0,const double*A,int N,int H,double*out,double*rew){
  for(int i=0;i<N;i++){ double z[MAXZ],zn[MAXZ],r; memcpy(z,z0+i*nz,nz*8);
    for(int t=0;t<H;t++){ f(ctx,z,A+(i*H+t)*na,zn,&r); memcpy(z,zn,nz*8); memcpy(out+(i*H+t)*nz,z,nz*8); rew[i*H+t]=r; } } }

/* ---------- cost: [goal x,y, wv, nhaz, (hx,hy,hr)*] for kind 0 ; kind 1 = maximise reward + stock value ---------- */
static double stage(int kind,const double*c,const double*z,double r,int last){
  if(kind==0){ double dx=z[0]-c[0],dy=z[1]-c[1],d=sqrt(dx*dx+dy*dy); double J=d+c[2]*(z[2]*z[2]+z[3]*z[3])*(d<0.35); int n=(int)c[3];
    for(int i=0;i<n;i++){ double hx=z[0]-c[4+3*i],hy=z[1]-c[5+3*i],h=c[6+3*i],q=sqrt(hx*hx+hy*hy); if(q<h+0.05)J+=20*(1+(h+0.05-q)/h);} return J*(last?4:1); }
  double J=-r; if(last)J-=c[0]*(z[0]+z[1]+z[2]); return J; }
/* CEM with AR(1)-coloured proposals. mu is warm start in / best mean out. returns best cost */
double cem(dyn_fn f,const void*ctx,int nz,int na,const double*z0,double lo,double hi,int H,int N,int iters,int elite,double sd0,double ar,int kind,const double*cost,unsigned long long seed,double*mu){
  double*A=malloc(N*H*na*8),*J=malloc(N*8),sd[MAXH*MAXA],best=1e300; double bestA[MAXH*MAXA]; Rng r={seed*2654435761ULL+88172645463325252ULL}; for(int i=0;i<5;i++)u01(&r);
  for(int i=0;i<H*na;i++)sd[i]=sd0; memcpy(bestA,mu,H*na*8);
  for(int it=0;it<iters;it++){
    for(int i=0;i<N;i++){ double*a=A+i*H*na; double e[MAXA]; for(int d=0;d<na;d++)e[d]=gauss(&r);
      for(int t=0;t<H;t++)for(int d=0;d<na;d++){ if(t)e[d]=ar*e[d]+sqrt(1-ar*ar)*gauss(&r); double v= i==0?mu[t*na+d]:(i==1&&it>0?bestA[t*na+d]:mu[t*na+d]+sd[t*na+d]*e[d]); a[t*na+d]=v<lo?lo:(v>hi?hi:v);}
      double z[MAXZ],zn[MAXZ],rw,s=0; memcpy(z,z0,nz*8); for(int t=0;t<H;t++){f(ctx,z,a+t*na,zn,&rw);memcpy(z,zn,nz*8);s+=stage(kind,cost,z,rw,t==H-1);} J[i]=s; if(s<best){best=s;memcpy(bestA,a,H*na*8);} }
    char*used=calloc(N,1); double m[MAXH*MAXA]={0},q[MAXH*MAXA]={0};
    for(int e=0;e<elite;e++){int b=-1;for(int i=0;i<N;i++)if(!used[i]&&(b<0||J[i]<J[b]))b=i;used[b]=1;for(int k=0;k<H*na;k++){double v=A[b*H*na+k];m[k]+=v;q[k]+=v*v;}}
    for(int k=0;k<H*na;k++){m[k]/=elite;double v=q[k]/elite-m[k]*m[k];sd[k]=0.2*sd[k]+0.8*sqrt(v>0?v:0)+0.02;mu[k]=0.1*mu[k]+0.9*m[k];} free(used); }
  memcpy(mu,bestA,H*na*8); free(A);free(J); return best; }

/* ---------- information gain of action sequences ----------
 * K hypotheses, each with coefficients (bank), scaled posterior covariance S (F x F), probability p, noise variance s2[k][y].
 * score = sum_k p_k * Y/2 * logdet(I + Phi S Phi^T) + min(H(M), sum_t MI_t(y;M))  (second term: pairwise-KL mixture estimate) */
void info_gain(const Bank*B,const double*S,const double*p,const double*s2,int K,int nz,int na,const double*z0,const double*A,int N,int H,double*param,double*disc){
  double HM=0; for(int k=0;k<K;k++)if(p[k]>1e-12)HM-=p[k]*log(p[k]);
  double*C=malloc(K*MAXF*MAXF*8);
  for(int i=0;i<N;i++){ for(int k=0;k<K;k++){int F=B[k].F;memcpy(C+k*MAXF*MAXF,S+k*MAXF*MAXF,F*F*8);}
    double z[MAXZ],zn[MAXZ],r,pg=0,dg=0; memcpy(z,z0,nz*8);
    for(int t=0;t<H;t++){ const double*a=A+(i*H+t)*na; double mean[8][MAXY],lev[8];
      for(int k=0;k<K;k++){ int F=B[k].F,Y=B[k].Y; double f[MAXF],g[MAXF]; features(B+k,z,a,f); double*c=C+k*MAXF*MAXF,q=0;
        for(int u=0;u<F;u++){double s=0;const double*cu=c+u*F;for(int v=0;v<F;v++)s+=cu[v]*f[v];g[u]=s;q+=s*f[u];}
        lev[k]=q; pg+=p[k]*0.5*Y*log1p(q); double iq=1/(1+q); for(int u=0;u<F;u++){double gu=g[u]*iq;double*cu=c+u*F;for(int v=0;v<F;v++)cu[v]-=gu*g[v];}
        for(int y=0;y<Y;y++){double s=0;for(int u=0;u<F;u++)s+=f[u]*B[k].W[u*Y+y];mean[k][y]=s;} }
      if(K>1)for(int k=0;k<K;k++){double s=0;for(int j=0;j<K;j++){double kl=0;for(int y=0;y<B[k].Y;y++){double vk=s2[k*MAXY+y]*(1+lev[k]),vj=s2[j*MAXY+y]*(1+lev[j]),d=mean[k][y]-mean[j][y];kl+=0.5*(vk/vj+d*d/vj-1-log(vk/vj));}s+=p[j]*exp(-kl);}if(p[k]>1e-12)dg-=p[k]*log(s);}
      bank_step(B,z,a,zn,&r); memcpy(z,zn,nz*8); }
    param[i]=pg; disc[i]=dg<HM?dg:HM; }
  free(C); }
