#ifndef ERRP_CDC_H
#define ERRP_CDC_H
#include <stdint.h>
void errp_cdc_feed(const uint8_t *data,uint32_t length);
void errp_cdc_poll(void);
#endif
