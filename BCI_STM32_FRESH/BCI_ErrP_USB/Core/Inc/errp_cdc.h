#ifndef ERRP_CDC_H
#define ERRP_CDC_H
#include <stdint.h>
/* Called by CDC_Receive_FS() after USB CDC initialization. */
void errp_cdc_feed(const uint8_t *data, uint32_t length);
/* Called in the main thread's while(1), NOT in a USB interrupt. */
void errp_cdc_poll(void);
#endif
