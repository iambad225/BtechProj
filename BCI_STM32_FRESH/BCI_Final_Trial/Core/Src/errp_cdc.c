#include "errp_cdc.h"
#include "eeg_protocol.h"
#include "eeg_pipeline.h"
#include "errp_inference.h"
#include "bci_controller.h"
#include "mi_model.h"
#include "usbd_cdc_if.h"
#include "usb_device.h"
#include "usbd_cdc.h"
#include "stm32f4xx_hal.h"
#include <string.h>
#include <stdio.h>
#include <math.h>
/* SPSC byte FIFO: USB ISR writes, main loop reads. Overflow is sticky until reset. */
static uint8_t queue[EEG_RX_CAP];
static volatile uint32_t wr,rd;
static volatile uint8_t overflow;
static uint8_t fault,ep_valid,mi_valid;
static float ep_f[78],mi_f[54];
static uint8_t tx[320];
static uint8_t header[4],payload[312];
static unsigned hp,pp,need;
static int command=-1;
static const char *const names[]={"EEG0","STAT","RST0","EVNT","ERPP","FILT","FTRS","MIPR","MIRN","MIFR","GATE","MID0","GO00","VER0"};
static const unsigned sizes[]={36,0,0,4,312,5,0,0,0,0,2,0,4,0};
void errp_cdc_feed(const uint8_t *data,uint32_t n){
 for(uint32_t k=0;k<n;k++){
  uint32_t w=wr;
  if(w-rd>=EEG_RX_CAP){overflow=1;return;}
  queue[w%EEG_RX_CAP]=data[k];__DMB();wr=w+1;
 }
}
/* Never overwrite the persistent transmit buffer while USB owns it. */
static int tx_idle(void){
 USBD_CDC_HandleTypeDef *h=(USBD_CDC_HandleTypeDef *)hUsbDeviceFS.pClassData;
 return h&&hUsbDeviceFS.dev_state==USBD_STATE_CONFIGURED&&!h->TxState;
}
static void send_bytes(const void *data,unsigned n){
 uint32_t start=HAL_GetTick();
 if(n>sizeof(tx))return;
 while(!tx_idle()){
  bci_poll(HAL_GetTick());
  if(HAL_GetTick()-start>100U){fault=1;bci_reset();return;}
  HAL_Delay(1);
 }
 memcpy(tx,data,n);
 if(CDC_Transmit_FS(tx,(uint16_t)n)!=USBD_OK){fault=1;bci_reset();}
}
static void line(const char *s){send_bytes(s,strlen(s));}
static void status(void){char s[100];snprintf(s,sizeof(s),"STAT:%lu,FAULT:%d,DIR:%d,STATE:%d\r\n",(unsigned long)eeg_count(),(int)(fault||overflow),bci_direction(),bci_state());line(s);}
static void binary(const char *tag,const float *v,unsigned n){uint8_t b[316];memcpy(b,tag,4);memcpy(b+4,v,n*4);send_bytes(b,4+n*4);}
static unsigned ppm(float x){return (unsigned)(fminf(fmaxf(x,0),1)*1000000.0f+0.5f);}
static void pred(int label,float p,uint32_t ms){char s[100];snprintf(s,sizeof(s),"PRED:%d,PPM:%u,DIR:%d,STATE:%d,MS:%lu\r\n",label,ppm(p),bci_direction(),bci_state(),(unsigned long)ms);line(s);}
static void execute(int c){
 uint32_t index,now=HAL_GetTick();float p=0;int label=-1;
 bci_samples(now,eeg_count());
 if(c==2){if(overflow){line("ERR:RX_OVERFLOW_RESET_BOARD\r\n");return;}fault=ep_valid=mi_valid=0;eeg_reset();bci_reset();line("OK:RESET\r\n");return;}
 if(c==1){status();return;}
 if(c==13){char s[48];snprintf(s,sizeof(s),"VER:TRIAL3,PWM:%d\r\n",BCI_ENABLE_PWM);line(s);return;}
 if(c==4){ /* old packet is independent of EEG stream, never moves actuator */
  float f[78];memcpy(f,payload,312);for(int i=0;i<78;i++)if(!isfinite(f[i])){line("ERR:NONFINITE\r\n");return;}
  label=errp_predict(f,&p);pred(label,p,HAL_GetTick()-now);HAL_GPIO_TogglePin(GPIOD,GPIO_PIN_12);return;
 }
 if(fault||overflow){if(c!=0)line("ERR:STREAM_FAULT_RESET\r\n");return;}
 switch(c){
 case 0:{float x[8];memcpy(&index,payload,4);memcpy(x,payload+4,32);if(eeg_push(index,x)){fault=1;bci_reset();}else bci_samples(HAL_GetTick(),eeg_count());break;}
 case 3:
  memcpy(&index,payload,4);ep_valid=0;
  {int active=bci_state()==BCI_FEEDBACK;
  if(eeg_errp(index,ep_f,&p,&label)){if(active)bci_reset();line("ERR:EPOCH_OR_MATH\r\n");return;}
  ep_valid=1;
  if(active&&!bci_feedback(HAL_GetTick(),eeg_count(),index,label,p)){bci_reset();line("ERR:FEEDBACK_TIMING_OR_GATE\r\n");return;}
  pred(label,p,HAL_GetTick()-now);HAL_GPIO_TogglePin(GPIOD,GPIO_PIN_12);break;}
 case 5:{float x[8];memcpy(&index,payload,4);if(payload[4]>1||eeg_filtered(index,payload[4],x))line("ERR:FILTER_INDEX\r\n");else binary("FLTR",x,8);break;}
 case 6:if(ep_valid)binary("FEAT",ep_f,78);else line("ERR:NO_FEATURES\r\n");break;
 case 7:case 8:{float q[3];char s[160];mi_valid=0;
  if(c==8&&!bci_mi_due(now,eeg_count())){line("ERR:MI_NOT_DUE\r\n");return;}
  int rc=c==8?eeg_mi_at(bci_mi_end(),mi_f,q,&label):eeg_mi(mi_f,q,&label);
  if(rc){if(c==8)bci_reset();line(rc==-3?"ERR:MI_UNTRAINED\r\n":"ERR:MI_WINDOW_OR_MATH\r\n");return;}
  mi_valid=1;int accepted=c==8?bci_accept_mi(HAL_GetTick(),eeg_count(),label,q[label]):0;
  if(accepted<0){bci_reset();line("ERR:MI_TIMING_OR_GATE\r\n");return;}
  snprintf(s,sizeof(s),"MI:%d,P0:%u,P1:%u,P2:%u,ACCEPT:%d,DIR:%d,STATE:%d,MS:%lu,MOVE:%lu\r\n",label,ppm(q[0]),ppm(q[1]),ppm(q[2]),accepted,bci_direction(),bci_state(),(unsigned long)(HAL_GetTick()-now),(unsigned long)(accepted?bci_move_index():0));line(s);break;}
 case 9:if(mi_valid)binary("MIFT",mi_f,54);else line("ERR:NO_MI_FEATURES\r\n");break;
 case 11:{char s[64];snprintf(s,sizeof(s),"MID:%s\r\n",mi_model_id());line(s);break;}
 case 12:memcpy(&index,payload,4);if(!bci_go(now,eeg_count(),index)){bci_reset();line("ERR:GO_TIMING_OR_GATE\r\n");return;}status();break;
 case 10:bci_gate(now,eeg_count(),payload[0]==1,payload[1]==1);status();break;
 default:break;
 }
}
void errp_cdc_poll(void){
 bci_poll(HAL_GetTick());if(overflow){fault=1;bci_reset();}
 /* Process bounded chunks; each frame is dispatched in main thread. */
 for(unsigned budget=0;budget<2048&&rd!=wr;budget++){
  uint32_t r=rd;__DMB();uint8_t b=queue[r%EEG_RX_CAP];__DMB();rd=r+1;
  if(command<0){
   if(hp<4)header[hp++]=b;else{memmove(header,header+1,3);header[3]=b;}
   if(hp<4)continue;
   for(unsigned k=0;k<sizeof(sizes)/sizeof(sizes[0]);k++)if(!memcmp(header,names[k],4)){command=(int)k;hp=0;pp=0;need=sizes[k];break;}
   if(command>=0&&need==0){execute(command);command=-1;}
  }else{payload[pp++]=b;if(pp==need){execute(command);command=-1;}}
 }
}
