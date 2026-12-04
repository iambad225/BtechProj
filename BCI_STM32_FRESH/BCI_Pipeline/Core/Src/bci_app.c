/* Glue: USB commands -> pipeline / loop / models; EMG bytes -> clench detector -> START / STOP;
 * the 10 kHz tick -> stepper. Everything except the two interrupt entry points runs in the main
 * loop, so no state is shared with an interrupt except the FIFOs and the stepper target. */
#include "bci_app.h"
#include "bci_config.h"
#include "bci_link.h"
#include "bci_loop.h"
#include "bci_model.h"
#include "eeg_pipeline.h"
#include "emg_detect.h"
#include "stepper.h"
#include "board.h"
#include <string.h>

#define CFG_VERSION 1U

static int fault;                  /* EEG stream broke: everything waits for RST0 */
static uint8_t emg_enable, emg_stream;
static uint16_t emg_stale_ms = 300;
static uint32_t last_emg_ms, last_emg_line_ms, last_led_ms;
static int emg_seen;

/* EMG digitiser bytes (UART interrupt -> main loop). Frame: A5 5A seq lo hi chk, chk = seq^lo^hi,
 * sample = int16 little-endian. */
static uint8_t emq[512];
static volatile uint32_t ew, er;
static uint8_t ef[6];
static unsigned en;
static uint32_t emg_bad;

static uint32_t u32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint16_t u16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static float f32(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }
static unsigned long hexf(float x) { uint32_t v; memcpy(&v, &x, 4); return (unsigned long)v; }
static unsigned ppm(float p) { return (unsigned)(fminf(fmaxf(p, 0.0f), 1.0f) * 1000000.0f + 0.5f); }

static void apply_defaults(void)
{
    loop_cfg c = {0, 30, 2000, 3000, 1500, 1500, 300, 4096, 0.5f, 0.0f};
    loop_set(&c);
    stepper_config(700, 0, 100);
    emg_params e = {500.0f, 50.0f, 25.0f, 80, 600};
    emg_config(&e);
    emg_enable = 0; emg_stream = 0; emg_stale_ms = 300;
}

static void emg_sample(float x, uint32_t now)
{
    last_emg_ms = now; emg_seen = 1;
    int ev = emg_push(x);
    if (ev == EMG_NONE) return;
    int st = loop_state();
    int used = 0;
    if (emg_enable && ev == EMG_SINGLE && st == S_LOCKED) used = loop_start("emg") == 0;
    else if (emg_enable && ev == EMG_DOUBLE && st != S_LOCKED) { loop_stop("emg"); used = 1; }
    link_line("CLENCH:type=%s,used=%d", ev == EMG_SINGLE ? "single" : "double", used);
}

static void reply_cfg(const uint8_t *p)
{
    if (p[0] != CFG_VERSION) { link_line("ERR:CFG_VERSION"); return; }
    loop_cfg c;
    c.manual = p[1]; c.flip_pct = p[3];
    c.settle_ms = u16(p + 4); c.mi_ms = u16(p + 6); c.hold_ms = u16(p + 8);
    c.event_timeout_ms = u16(p + 10); c.step_deg_x10 = u16(p + 12); c.steps_per_rev = u16(p + 16);
    c.veto = f32(p + 20); c.mi_min_p = f32(p + 24);
    loop_set(&c);
    stepper_config(u16(p + 14), p[2], 100);
    emg_params e;
    e.on = f32(p + 28); e.off = f32(p + 32); e.min_on_ms = u16(p + 36); e.double_ms = u16(p + 38);
    e.fs = (float)u16(p + 40);
    emg_config(&e);
    emg_enable = p[18] ? 1 : 0; emg_stream = p[19] ? 1 : 0;
    emg_stale_ms = u16(p + 42) ? u16(p + 42) : 300;
    link_line("CFG:ok,manual=%d,emg=%d", c.manual ? 1 : 0, emg_enable);
}

static void on_cmd(int c, const uint8_t *p)
{
    uint32_t now = board_millis();
    switch (c) {
    case C_EEG0: {
        if (fault) return;
        float x[BCI_NCH];
        memcpy(x, p + 4, sizeof x);
        if (eeg_push(u32(p), x)) {
            fault = 1;
            loop_stop("stream_fault");
            link_line("ERR:STREAM,expected=%lu,got=%lu", (unsigned long)eeg_count(), (unsigned long)u32(p));
        }
        return;
    }
    case C_STAT:
        link_line("STAT:n=%lu,fault=%d,state=%s,pos=%ld,mi=%d,errp=%d,drop=%lu,emg=%d",
                  (unsigned long)eeg_count(), fault || link_overflowed(), loop_state_name(loop_state()),
                  (long)stepper_position(), bci_model_mi() != 0, bci_model_errp() != 0,
                  (unsigned long)link_tx_dropped(), emg_seen && now - last_emg_ms < emg_stale_ms);
        return;
    case C_RST0:
        loop_stop("reset");
        eeg_reset(); emg_reset(); link_clear_overflow(); fault = 0;
        link_line("OK:RESET");
        return;
    case C_VER0:
        link_line("VER:fw=%s,board=%s,math=%s,fs=%u,proto=1", BCI_FW_NAME, board_name(), BCI_MATH_NAME, BCI_FS);
        return;
    case C_MID0:
        link_line("MID:mi=%s,errp=%s", bci_model_id(BCI_MODEL_MI), bci_model_id(BCI_MODEL_ERRP));
        return;
    case C_CFG0:
        reply_cfg(p);
        return;
    case C_RUN0:
        if (p[0]) {
            if (emg_enable) { link_line("ERR:START_IS_EMG"); return; }   /* SPACE start is off in EMG mode */
            int rc = loop_start("pc");
            if (rc) link_line(rc == -1 ? "ERR:NO_MODEL" : "ERR:NO_EEG");
        } else {
            loop_stop("pc");                                              /* a stop always works */
        }
        return;
    case C_EVNT:
        if (loop_event(u32(p), u32(p + 4))) link_line("ERR:EVENT_REJECTED,seq=%lu", (unsigned long)u32(p));
        return;
    case C_MANU:
        if (loop_manual(p[0])) link_line("ERR:NOT_WAITING_FOR_KEY");
        return;
    case C_MODB: {
        if (loop_state() != S_LOCKED) { link_line("ERR:MOD_LOOP_RUNNING"); return; }
        char id[BCI_ID_LEN];
        memcpy(id, p + 5, BCI_ID_LEN);
        int rc = bci_model_begin(p[0], u32(p + 1), id);
        if (rc) link_line("ERR:MOD_BEGIN_%d", -rc);
        return;
    }
    case C_MODC:
        if (bci_model_chunk(u32(p), p + 4, 64)) link_line("ERR:MOD_CHUNK");
        return;
    case C_MODE: {
        int rc = bci_model_end(u32(p));
        if (rc) link_line("ERR:MOD_END_%d", -rc);
        else link_line("MOD:ok,mi=%s,errp=%s", bci_model_id(BCI_MODEL_MI), bci_model_id(BCI_MODEL_ERRP));
        return;
    }
    case C_EMGI:
        emg_sample(f32(p), now);
        return;
    case C_TERR: {                      /* test: ErrP at a given index, no motion */
        float pe = 0;
        uint32_t t = board_cycles();
        int rc = eeg_errp(u32(p), &pe);
        uint32_t us = (board_cycles() - t) / board_cycles_per_us();
        if (rc) link_line("ERR:TERR_%d", -rc);
        else link_line("TERR:ev=%lu,p=%u,us=%lu,h=%08lx", (unsigned long)u32(p), ppm(pe), (unsigned long)us, hexf(pe));
        return;
    }
    case C_TMI0: {                      /* test: MI on the window ending at a given index */
        float pl = 0, pr = 0;
        uint32_t t = board_cycles();
        int rc = eeg_mi(u32(p), &pl, &pr);
        uint32_t us = (board_cycles() - t) / board_cycles_per_us();
        if (rc) link_line("ERR:TMI_%d", -rc);
        else link_line("TMI:end=%lu,pl=%u,pr=%u,us=%lu,h=%08lx", (unsigned long)u32(p), ppm(pl), ppm(pr),
                       (unsigned long)us, hexf(pr));
        return;
    }
    case C_TFLT: {
        float x[BCI_NCH];
        if (eeg_filtered(u32(p), p[4], x)) { link_line("ERR:TFLT"); return; }
        link_line("FLT:i=%lu,b=%d,v=%08lx %08lx %08lx %08lx %08lx %08lx %08lx %08lx", (unsigned long)u32(p), p[4],
                  hexf(x[0]), hexf(x[1]), hexf(x[2]), hexf(x[3]), hexf(x[4]), hexf(x[5]), hexf(x[6]), hexf(x[7]));
        return;
    }
    case C_TFEA: {
        unsigned n = 0;
        const float *f = eeg_last_features(p[0] ? EEG_BAND_MI : EEG_BAND_ERRP, &n);
        static char s[BCI_EP_FEAT * 9 + 1];
        for (unsigned i = 0; i < n; i++) {
            static const char hx[] = "0123456789abcdef";
            uint32_t v; memcpy(&v, &f[i], 4);
            for (int k = 0; k < 8; k++) s[i * 9 + k] = hx[(v >> (28 - 4 * k)) & 15];
            s[i * 9 + 8] = ' ';
        }
        s[n ? n * 9 - 1 : 0] = 0;
        link_line("FEA:b=%d,v=%s", p[0] ? 1 : 0, s);
        return;
    }
    default:
        return;
    }
}

void bci_app_init(void)
{
    bci_model_init();
    eeg_reset();
    link_init(on_cmd);
    stepper_init();
    loop_init();
    apply_defaults();
    emg_reset();
    fault = 0; ew = er = 0; en = 0; emg_bad = 0; emg_seen = 0;
    board_led(0);
    board_start();
}

void bci_app_usb_rx(const uint8_t *data, uint32_t n) { link_feed(data, n); }
void bci_app_tick(void) { stepper_tick(); }

void bci_app_emg_byte(uint8_t b)
{
    uint32_t w = ew;
    if (w - er >= sizeof emq) return;           /* full: drop (the stale check will notice) */
    emq[w % sizeof emq] = b;
    __sync_synchronize();
    ew = w + 1;
}

static void emg_parse(uint32_t now)
{
    while (er != ew) {
        uint8_t b = emq[er % sizeof emq];
        __sync_synchronize();
        er++;
        if (en == 0 && b != 0xA5) continue;
        if (en == 1 && b != 0x5A) { en = b == 0xA5 ? 1 : 0; continue; }
        ef[en++] = b;
        if (en < 6) continue;
        en = 0;
        if ((uint8_t)(ef[2] ^ ef[3] ^ ef[4]) != ef[5]) { emg_bad++; continue; }
        int16_t v = (int16_t)(ef[3] | (ef[4] << 8));
        emg_sample((float)v, now);
    }
}

void bci_app_poll(void)
{
    uint32_t now = board_millis();
    if (link_overflowed() && !fault) {
        fault = 1;
        loop_stop("usb_overflow");
        link_line("ERR:RX_OVERFLOW");
    }
    link_poll();
    emg_parse(now);
    /* in EMG mode, a dead EMG link must stop the loop: the stop gesture would be lost */
    if (emg_enable && loop_state() != S_LOCKED && (!emg_seen || now - last_emg_ms > emg_stale_ms))
        loop_stop("emg_stale");
    loop_poll(now);
    if (emg_stream && now - last_emg_line_ms >= 40U) {
        last_emg_line_ms = now;
        link_line("EMG:env=%ld,act=%d,fresh=%d", (long)(emg_envelope() * 1000.0f), emg_active(),
                  emg_seen && now - last_emg_ms < emg_stale_ms);
    }
    if (now - last_led_ms >= (loop_state() == S_LOCKED ? 1000U : 200U)) {   /* heartbeat LED */
        static int on;
        last_led_ms = now; on = !on; board_led(on);
    }
    link_flush();
}
