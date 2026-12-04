/* USB CDC link to the PC.
 * PC -> MCU: 4-byte ASCII tag + fixed-size little-endian payload (TRIAL3's framing).
 * MCU -> PC: ASCII lines "TAG:key=value,...\r\n" (integers only, so newlib-nano needs no float
 * printf), sent from a transmit ring whenever USB is free, so nothing blocks the main loop. */
#ifndef BCI_LINK_H
#define BCI_LINK_H
#include <stdint.h>

#define LINK_RX_CAP 4096U
#define LINK_TX_CAP 4096U
#define LINK_MAX_PAYLOAD 68U

typedef void (*link_handler)(int cmd, const uint8_t *payload);

void link_init(link_handler h);
void link_feed(const uint8_t *data, uint32_t n);   /* USB receive interrupt */
void link_poll(void);                              /* main loop: parse frames, then flush */
void link_flush(void);
int link_line(const char *fmt, ...);               /* queue one line; -1 if it doesn't fit */
int link_overflowed(void);                         /* receive FIFO overflowed (sticky until reset) */
void link_clear_overflow(void);
uint32_t link_tx_dropped(void);

/* command indices, in this order */
enum { C_EEG0, C_STAT, C_RST0, C_VER0, C_MID0, C_CFG0, C_RUN0, C_EVNT, C_MANU, C_MODB, C_MODC,
       C_MODE, C_EMGI, C_TERR, C_TMI0, C_TFLT, C_TFEA, C_COUNT };
#endif
