#include "stm32f4xx_hal.h"
#include "usb_device.h"
#include "usbd_cdc.h"
#include <string.h>
static USBD_CDC_HandleTypeDef cdc;
USBD_HandleTypeDef hUsbDeviceFS={&cdc,3};
static uint32_t now;
uint8_t reply[4096];unsigned reply_len;
uint32_t HAL_GetTick(void){return now;}
void HAL_Delay(uint32_t t){now+=t;}
void HAL_GPIO_TogglePin(int a,int b){(void)a;(void)b;}
uint8_t CDC_Transmit_FS(uint8_t *b,uint16_t n){memcpy(reply+reply_len,b,n);reply_len+=n;return 0;}
void stub_advance(uint32_t t){now+=t;}
