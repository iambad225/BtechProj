#include "bci_link.h"
#include "board.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static const char tags[C_COUNT][5] = {"EEG0", "STAT", "RST0", "VER0", "MID0", "CFG0", "RUN0", "EVNT",
                                      "MANU", "MODB", "MODC", "MODE", "EMGI", "TERR", "TMI0", "TFLT", "TFEA"};
static const uint8_t sizes[C_COUNT] = {36, 0, 0, 0, 0, 44, 1, 8, 1, 21, 68, 4, 4, 4, 4, 5, 1};

/* receive: single-producer (USB interrupt) / single-consumer (main loop) byte FIFO */
static uint8_t rxq[LINK_RX_CAP];
static volatile uint32_t wr, rd;
static volatile uint8_t overflow;
static uint8_t header[4], payload[LINK_MAX_PAYLOAD];
static unsigned hp, pp, need;
static int cmd = -1;
static uint32_t last_rx_ms;
static link_handler handler;

/* transmit ring */
static uint8_t txq[LINK_TX_CAP];
static uint32_t tw, tr;
static uint32_t dropped;
static uint8_t txbuf[512];

void link_init(link_handler h)
{
    handler = h;
    wr = rd = 0; overflow = 0; hp = pp = need = 0; cmd = -1;
    tw = tr = 0; dropped = 0;
}

int link_overflowed(void) { return overflow; }
void link_clear_overflow(void) { overflow = 0; rd = wr; hp = 0; cmd = -1; }
uint32_t link_tx_dropped(void) { return dropped; }

void link_feed(const uint8_t *data, uint32_t n)
{
    for (uint32_t k = 0; k < n; k++) {
        uint32_t w = wr;
        if (w - rd >= LINK_RX_CAP) { overflow = 1; return; }
        rxq[w % LINK_RX_CAP] = data[k];
        __sync_synchronize();
        wr = w + 1;
    }
}

static void parse(void)
{
    uint32_t now = board_millis();
    if (cmd >= 0 && rd == wr && now - last_rx_ms > 200U) { cmd = -1; hp = 0; }   /* stale partial frame */
    for (unsigned budget = 0; budget < 2048 && rd != wr; budget++) {
        uint32_t r = rd;
        __sync_synchronize();
        uint8_t b = rxq[r % LINK_RX_CAP];
        __sync_synchronize();
        rd = r + 1;
        last_rx_ms = now;
        if (cmd < 0) {
            if (hp < 4) header[hp++] = b;
            else { memmove(header, header + 1, 3); header[3] = b; }
            if (hp < 4) continue;
            for (int k = 0; k < C_COUNT; k++)
                if (!memcmp(header, tags[k], 4)) { cmd = k; hp = 0; pp = 0; need = sizes[k]; break; }
            if (cmd >= 0 && need == 0) { int c = cmd; cmd = -1; handler(c, payload); }
        } else {
            payload[pp++] = b;
            if (pp == need) { int c = cmd; cmd = -1; handler(c, payload); }
        }
    }
}

void link_flush(void)
{
    if (tw == tr || !board_usb_ready()) return;
    uint32_t n = tw - tr;
    if (n > sizeof txbuf) n = sizeof txbuf;
    if (n > 1 && n % 64 == 0) n--;              /* never a multiple of the 64-byte USB packet */
    for (uint32_t i = 0; i < n; i++) txbuf[i] = txq[(tr + i) % LINK_TX_CAP];
    if (board_usb_send(txbuf, (uint16_t)n) == 0) tr += n;
}

void link_poll(void)
{
    parse();
    link_flush();
}

int link_line(const char *fmt, ...)
{
    static char s[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(s, sizeof s - 2, fmt, ap);
    va_end(ap);
    if (n < 0 || n >= (int)sizeof s - 2) { dropped++; return -1; }
    s[n++] = '\r'; s[n++] = '\n';
    if ((uint32_t)n > LINK_TX_CAP - (tw - tr)) { dropped++; return -1; }
    for (int i = 0; i < n; i++) txq[(tw + i) % LINK_TX_CAP] = (uint8_t)s[i];
    tw += n;
    link_flush();
    return 0;
}
