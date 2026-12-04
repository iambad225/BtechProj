#include "bci_controller.h"
#include <math.h>
#if BCI_ENABLE_PWM
extern void Servo_SetAngle(uint16_t angle);
#endif
static int state,dir,previous,gate_ok,prev_clench,seen_release;
static uint32_t heartbeat,last_sample_ms,last_samples,started,start_samples,go_index,move_index;
static void move(int d){dir=d;
#if BCI_ENABLE_PWM
 Servo_SetAngle(d==1?45:d==2?135:90);
#endif
}
static void lock(void){state=BCI_LOCKED;seen_release=0;previous=0;move(0);}
void bci_reset(void){gate_ok=prev_clench=0;heartbeat=last_sample_ms=last_samples=started=start_samples=go_index=move_index=0;lock();}
static void transition(int s,uint32_t now,uint32_t samples){state=s;started=now;start_samples=samples;}
void bci_poll(uint32_t now){
 if(!gate_ok||now-heartbeat>BCI_GATE_TIMEOUT){gate_ok=0;if(state!=BCI_LOCKED)lock();return;}
 if(state==BCI_LOCKED)return;
 if(now-last_sample_ms>500U){lock();return;}
 uint32_t elapsed=now-started;
 if((state==BCI_CLENCH&&elapsed>8000U)||(state==BCI_SETTLE&&elapsed>6000U)||(state==BCI_READY&&elapsed>2000U)||(state==BCI_MI&&elapsed>4000U)||(state==BCI_FEEDBACK&&elapsed>3000U)||(state==BCI_REST&&elapsed>3500U))lock();
}
void bci_samples(uint32_t now,uint32_t samples){
 if(samples!=last_samples){last_sample_ms=now;last_samples=samples;}
 bci_poll(now);
 if(samples<start_samples)return;
 if(state==BCI_SETTLE&&now-started>=BCI_SETTLE_MS&&samples-start_samples>=BCI_SETTLE_SAMPLES)transition(BCI_READY,now,samples);
 if(state==BCI_REST&&now-started>=BCI_REST_MS&&samples-start_samples>=BCI_REST_SAMPLES)transition(BCI_READY,now,samples);
}
void bci_gate(uint32_t now,uint32_t samples,int valid,int clench){
 bci_poll(now);
 if(!valid){gate_ok=0;prev_clench=0;lock();return;}
 gate_ok=1;heartbeat=now;
 if(clench&&!prev_clench){
  if(state==BCI_LOCKED&&seen_release&&samples>=750U)transition(BCI_CLENCH,now,samples);
  else if(state!=BCI_LOCKED)lock(); /* second clench stops session */
 }else if(!clench){
  if(state==BCI_CLENCH&&prev_clench)transition(BCI_SETTLE,now,samples);
  if(state==BCI_LOCKED)seen_release=1;
 }
 prev_clench=!!clench;
 bci_samples(now,samples);
}
int bci_go(uint32_t now,uint32_t samples,uint32_t event){
 bci_samples(now,samples);
 /* GUI sample-clock estimate may be slightly ahead of received samples. */
 if(state!=BCI_READY||prev_clench||event<start_samples||event<50U||event>UINT32_MAX-500U||
    (event>samples?event-samples:samples-event)>125U)return 0;
 go_index=event;transition(BCI_MI,now,samples);return 1;
}
uint32_t bci_mi_end(void){return go_index+BCI_MI_SAMPLES;}
int bci_mi_due(uint32_t now,uint32_t samples){bci_samples(now,samples);return state==BCI_MI&&samples>=bci_mi_end();}
int bci_accept_mi(uint32_t now,uint32_t samples,int label,float confidence){
 if(!bci_mi_due(now,samples))return -1;
 if((label!=1&&label!=2)||!isfinite(confidence)||confidence<BCI_MI_CONFIDENCE||confidence>1.0f){transition(BCI_REST,now,samples);return 0;}
#if BCI_ENABLE_PWM
 /* No physical motion means no movement-locked ErrP stimulus. */
 if(label==dir){transition(BCI_REST,now,samples);return 0;}
#endif
 previous=dir;move(label);move_index=samples;transition(BCI_FEEDBACK,now,samples);return 1;
}
uint32_t bci_move_index(void){return move_index;}
int bci_feedback(uint32_t now,uint32_t samples,uint32_t event,int err,float prob){
 bci_samples(now,samples);
 if(state!=BCI_FEEDBACK)return 0;
 if(event<50U||event<move_index||event-move_index>125U||event>samples||samples-event<200U||!isfinite(prob)||prob<0||prob>1||(err!=0&&err!=1)){lock();return 0;}
 if(err||prob>=BCI_ERRP_THRESHOLD)move(previous); /* veto, not opposite class */
 transition(BCI_REST,now,samples);return 1;
}
int bci_direction(void){return dir;}
int bci_state(void){return state;}
