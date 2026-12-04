#include "eeg_math.h"
#include <math.h>
#include <string.h>
/* Ledoit-Wolf with mean centering, population covariance and identity shrinkage. */
int eeg_covariance(const float *x,int n,int d,double *c){
 if(n<2||d<1||d>12) return -1;
 double mean[12]={0},z[12],m4=0,mu=0,csq=0;
 memset(c,0,(size_t)d*d*sizeof(double));
 for(int t=0;t<n;t++)for(int i=0;i<d;i++)mean[i]+=x[t*d+i];
 for(int i=0;i<d;i++)mean[i]/=n;
 for(int t=0;t<n;t++){
  double norm=0;
  for(int i=0;i<d;i++){z[i]=x[t*d+i]-mean[i];norm+=z[i]*z[i];}
  m4+=norm*norm;
  for(int i=0;i<d;i++)for(int j=i;j<d;j++)c[i*d+j]+=z[i]*z[j];
 }
 for(int i=0;i<d;i++)for(int j=i;j<d;j++){c[i*d+j]/=n;c[j*d+i]=c[i*d+j];}
 for(int i=0;i<d;i++)mu+=c[i*d+i];
 mu/=d;
 for(int i=0;i<d*d;i++)csq+=c[i]*c[i];
 double delta=(csq-d*mu*mu)/d, beta=(m4/n-csq)/(d*n);
 double shrink=delta>0?fmin(fmax(beta/delta,0),1):0;
 for(int i=0;i<d;i++)for(int j=0;j<d;j++)c[i*d+j]=(1-shrink)*c[i*d+j]+(i==j?shrink*mu:0);
 return 0;
}
/* Cyclic Jacobi symmetric eigensolver; log of whitened covariance. */
int eeg_tangent(const double *c,const double *ref,int d,double *out){
 if(d<1||d>12)return -1;
 double a[144],tmp[144],v[144],ev[12];
 for(int i=0;i<d;i++)for(int j=0;j<d;j++){
  double z=0;for(int k=0;k<d;k++)z+=ref[i*d+k]*c[k*d+j];tmp[i*d+j]=z;
 }
 for(int i=0;i<d;i++)for(int j=0;j<d;j++){
  double z=0;for(int k=0;k<d;k++)z+=tmp[i*d+k]*ref[k*d+j];a[i*d+j]=z;v[i*d+j]=(i==j);
 }
 for(int i=0;i<d;i++)for(int j=i+1;j<d;j++)a[i*d+j]=a[j*d+i]=(a[i*d+j]+a[j*d+i])*0.5;
 int converged=0;
 for(int sweep=0;sweep<50;sweep++){
  double off=0,scale=0;
  for(int i=0;i<d;i++){scale=fmax(scale,fabs(a[i*d+i]));for(int j=i+1;j<d;j++)off=fmax(off,fabs(a[i*d+j]));}
  if(off<=1e-14*fmax(scale,1e-20)){converged=1;break;}
  for(int i=0;i<d;i++)for(int j=i+1;j<d;j++){
   double b=a[i*d+j]; if(fabs(b)<=1e-16*fmax(scale,1e-20))continue;
   double tau=(a[j*d+j]-a[i*d+i])/(2*b),t=copysign(1.0,tau)/(fabs(tau)+hypot(1.0,tau)),co=1/sqrt(1+t*t),si=t*co;
   a[i*d+i]-=t*b;a[j*d+j]+=t*b;a[i*d+j]=a[j*d+i]=0;
   for(int k=0;k<d;k++){
    if(k!=i&&k!=j){double u=a[k*d+i],w=a[k*d+j];a[k*d+i]=a[i*d+k]=co*u-si*w;a[k*d+j]=a[j*d+k]=si*u+co*w;}
    double u=v[k*d+i],w=v[k*d+j];v[k*d+i]=co*u-si*w;v[k*d+j]=si*u+co*w;
   }
  }
 }
 if(!converged)return -2;
 for(int k=0;k<d;k++){if(!isfinite(a[k*d+k]))return -3;ev[k]=log(fmax(a[k*d+k],1e-12));}
 int q=0;for(int i=0;i<d;i++)for(int j=i;j<d;j++){
  double z=0;for(int k=0;k<d;k++)z+=v[i*d+k]*ev[k]*v[j*d+k];out[q++]=z*(i==j?1:sqrt(2.0));
 }
 return 0;
}
