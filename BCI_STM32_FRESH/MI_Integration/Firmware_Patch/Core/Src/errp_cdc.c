/* Shared USB CDC parser. Existing ERPP protocol preserved. MIQ1 identifies model;
 * MIP1 carries little-endian uint32 sequence + 54 float32 features. One outstanding request.
 * The existing CDC_Receive_FS callback must still call errp_cdc_feed(Buf,*Len).
 */
#include "errp_cdc.h"
#include "errp_inference.h"
#include "mi_model.h"
#include "usbd_cdc_if.h"
#include "stm32f4xx_hal.h"
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#define ERRP_BYTES (78U*4U)
#define MI_BYTES (4U+MI_FEATURES*4U)
enum { NONE, ERRP, MI, QUERY };
static uint8_t rx[ERRP_BYTES];
static volatile uint8_t ready=NONE;
static uint8_t kind=NONE, hp=0;
static uint16_t pos=0, need=0;
static uint32_t last_byte=0;
static char hdr[4];
void errp_cdc_feed(const uint8_t *bytes,uint32_t count) {
    if (ready) return;
    uint32_t now=HAL_GetTick();
    if ((uint32_t)(now-last_byte)>500U) {kind=NONE; hp=0; pos=0; need=0;}
    last_byte=now;
    for(uint32_t i=0;i<count;++i) {
        uint8_t b=bytes[i];
        if(kind==NONE) {
            if(hp==0 && b!='E' && b!='M') continue;
            hdr[hp++]=(char)b;
            if(hp<4) {
                if(memcmp(hdr,"ERPP",hp)!=0 && memcmp(hdr,"MIP1",hp)!=0 && memcmp(hdr,"MIQ1",hp)!=0) {
                    hp=0; if(b=='E'||b=='M') hdr[hp++]=(char)b;
                }
                continue;
            }
            hp=0; pos=0;
            if(memcmp(hdr,"ERPP",4)==0) {kind=ERRP; need=ERRP_BYTES;}
            else if(memcmp(hdr,"MIP1",4)==0) {kind=MI; need=MI_BYTES;}
            else if(memcmp(hdr,"MIQ1",4)==0) {ready=QUERY; return;}
            else if(b=='E'||b=='M') hdr[hp++]=(char)b;
        } else {
            rx[pos++]=b;
            if(pos==need) {uint8_t k=kind; kind=NONE; pos=0; __DMB(); ready=k; return;}
        }
    }
}
/* Alternate persistent buffers so BUSY retries never overwrite the previous in-flight USB bytes. */
static char tx[2][96]; static unsigned slot=0;
static void send_line(const char *line) {
    char *p=tx[slot]; snprintf(p,96,"%s",line); uint32_t start=HAL_GetTick();
    for(;;) {
        uint8_t s=CDC_Transmit_FS((uint8_t *)p,(uint16_t)strlen(p));
        if(s==USBD_OK) {slot^=1U; return;}
        if(s!=USBD_BUSY || (uint32_t)(HAL_GetTick()-start)>250U) return;
        HAL_Delay(1);
    }
}
static unsigned long ppm(float p) { if(p<0)p=0; if(p>1)p=1; return (unsigned long)(p*1000000.0f+.5f); }
void errp_cdc_poll(void) {
    uint8_t k=ready; if(!k)return; __DMB();
    float f[78]; uint32_t seq=0;
    if(k==ERRP) memcpy(f,rx,ERRP_BYTES);
    else if(k==MI) {memcpy(&seq,rx,4); memcpy(f,rx+4,MI_FEATURES*4U);}
    __DMB(); ready=NONE;
    char response[96];
    if(k==QUERY) {snprintf(response,sizeof(response),"MIINFO:%s,N:%u\r\n",mi_model_id(),(unsigned)MI_FEATURES);send_line(response);return;}
    unsigned n=k==ERRP?78U:MI_FEATURES;
    for(unsigned i=0;i<n;++i) if(!isfinite(f[i])) {send_line("ERR:NONFINITE\r\n");return;}
    if(k==ERRP) {
        float p; int pred=errp_predict(f,&p);
        snprintf(response,sizeof(response),"PRED:%d,PPM:%lu\r\n",pred,ppm(p));
    } else {
        float p[3]; int pred=mi_predict(f,p);
        if(pred<0) {send_line("ERR:MI_UNTRAINED_OR_INVALID\r\n");return;}
        snprintf(response,sizeof(response),"MI:%lu,C:%d,P0:%lu,P1:%lu,P2:%lu\r\n",(unsigned long)seq,pred,ppm(p[0]),ppm(p[1]),ppm(p[2]));
    }
    send_line(response); HAL_GPIO_TogglePin(GPIOD,GPIO_PIN_12);
}
