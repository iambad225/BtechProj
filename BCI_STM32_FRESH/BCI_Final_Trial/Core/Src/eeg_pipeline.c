#include "eeg_pipeline.h"
#include "eeg_math.h"
#include "errp_parameters.h"
#include "errp_inference.h"
#include "mi_parameters.h"
#include "mi_model.h"
#include <math.h>
#include <string.h>
/* Two parallel causal SOS filters, independent state. Filter arithmetic double,
 * stored filtered samples float. Statically allocated workspaces: no heap. */
static float ring_e[EEG_RING][8],ring_m[EEG_RING][8];
static double state[2][4][8][2];
static uint32_t count;
static int valid=1;
static union {float errp[250][8];float mi[500][8];} epoch;
static float augmented[250][12];
void eeg_reset(void){count=0;valid=1;memset(state,0,sizeof(state));}
uint32_t eeg_count(void){return count;}
int eeg_push(uint32_t index,const float x[8]){
 if(!valid||index!=count||count==UINT32_MAX){valid=0;return -1;}
 for(int ch=0;ch<8;ch++)if(!isfinite(x[ch])){valid=0;return -2;}
 for(int mode=0;mode<2;mode++){
  const double *s=mode?mi_sos:ep_sos,*zi=mode?mi_zi:ep_zi;
  for(int ch=0;ch<8;ch++){
   double z=x[ch];
   for(int k=0;k<4;k++){
    double *q=state[mode][k][ch];const double *b=s+6*k;
    if(!count){q[0]=zi[2*k]*x[ch];q[1]=zi[2*k+1]*x[ch];}
    double y=b[0]*z+q[0];q[0]=b[1]*z-b[4]*y+q[1];q[1]=b[2]*z-b[5]*y;z=y;
   }
   if(!isfinite(z)||fabs(z)>1e30){valid=0;return -2;}
   if(mode)ring_m[count%EEG_RING][ch]=(float)z;else ring_e[count%EEG_RING][ch]=(float)z;
  }
 }
 count++;return 0;
}
int eeg_filtered(uint32_t index,int mi,float out[8]){
 if(!valid||index>=count||count-index>EEG_RING)return -1;
 memcpy(out,mi?ring_m[index%EEG_RING]:ring_e[index%EEG_RING],8*sizeof(float));return 0;
}
int errp_features(const float x[250][8],float out[78]){
 double mean[8]={0},c[144],f[78];
 for(int t=0;t<50;t++)for(int k=0;k<8;k++)mean[k]+=x[t][k]/50.0;
 for(int t=0;t<250;t++){
  for(int k=0;k<8;k++)augmented[t][k]=(float)ep_p[k*250+t];
  for(int j=0;j<4;j++){double z=0;for(int k=0;k<8;k++)z+=(x[t][k]-mean[k])*ep_w[k*4+j];augmented[t][8+j]=(float)z;}
 }
 if(eeg_covariance(&augmented[0][0],250,12,c)||eeg_tangent(c,ep_iref,12,f))return -1;
 for(int i=0;i<78;i++){out[i]=(float)f[i];if(!isfinite(out[i]))return -2;}return 0;
}
int eeg_errp(uint32_t event,float out[78],float *p,int *label){
 if(!valid||event<50||event>UINT32_MAX-200||count<event+200||count-(event-50)>EEG_RING)return -1;
 for(unsigned t=0;t<250;t++)if(eeg_filtered(event-50+t,0,epoch.errp[t]))return -1;
 if(errp_features(epoch.errp,out))return -2;
 *label=errp_predict(out,p);return 0;
}
#if MI_READY
/* SciPy Welch: 250-point periodic Hann, 50% overlap, detrend each segment,
 * density scaling, one-sided bins 8..30; direct DFT avoids a library dependency. */
static float cos_step[23],sin_step[23],hann[250];
static double norm;static int tables_ready;
static void mi_tables(void){
 if(tables_ready)return;
 const double pi=3.14159265358979323846;norm=0;
 for(int t=0;t<250;t++){hann[t]=(float)(0.5-0.5*cos(2*pi*t/250));norm+=(double)hann[t]*hann[t];}
 for(int k=8;k<=30;k++){cos_step[k-8]=(float)cos(2*pi*k/250);sin_step[k-8]=(float)sin(2*pi*k/250);}
 tables_ready=1;
}
#endif
int mi_features(const float x[500][8],float out[54]){
#if MI_READY
 double c[64],f[54],powers[2][8]={{0}};
 if(eeg_covariance(&x[0][0],500,8,c)||eeg_tangent(c,mi_iref,8,f))return -1;
 mi_tables();
 for(int s=0;s<3;s++)for(int ch=0;ch<8;ch++){
  double avg=0;float y[250];for(int t=0;t<250;t++)avg+=x[s*125+t][ch]/250.0;
  for(int t=0;t<250;t++)y[t]=(float)((x[s*125+t][ch]-avg)*hann[t]);
  for(int k=8;k<=30;k++){
   float re=0,im=0,co=1,si=0,cs=cos_step[k-8],sn=sin_step[k-8];for(int t=0;t<250;t++){re+=y[t]*co;im+=y[t]*si;float nc=co*cs-si*sn;si=si*cs+co*sn;co=nc;}
   powers[k<13?0:1][ch]+=2.0*((double)re*re+(double)im*im)/(250*norm*3);
  }
 }
 for(int b=0;b<2;b++)for(int ch=0;ch<8;ch++)f[36+8*b+ch]=log(fmax(powers[b][ch],1e-12));
 f[52]=f[39]-f[41];f[53]=f[47]-f[49];
 for(int k=0;k<54;k++){out[k]=(float)((f[k]-mi_mean[k])/mi_scale[k]);if(!isfinite(out[k]))return -2;}
 return 0;
#else
 (void)x;(void)out;return -3;
#endif
}
int eeg_mi_at(uint32_t end,float out[54],float p[3],int *label){
 if(!MI_READY)return -3;
 if(!valid||end<500||end>count||count-(end-500)>EEG_RING)return -1;
 for(unsigned t=0;t<500;t++)if(eeg_filtered(end-500+t,1,epoch.mi[t]))return -1;
 if(mi_features(epoch.mi,out))return -2;
 *label=mi_predict(out,p);return *label<0?-2:0;
}

int eeg_mi(float out[54],float p[3],int *label){return eeg_mi_at(count,out,p,label);}
