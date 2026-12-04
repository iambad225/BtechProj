/* The MI + ErrP loop, run by the STM32 (replaces TRIAL3's PC-cued bci_controller):
 * LOCKED -> SETTLE -> MI (or MANUAL in the arrow-key fallback) -> move -> EVENT (wait for the PC's
 * feedback-onset sample index) -> ERRP (wait until 0.8 s after it, score) -> keep or step back
 * -> HOLD -> MI ... A stop, stale EEG or a stream fault returns to LOCKED at once. */
#ifndef BCI_LOOP_H
#define BCI_LOOP_H
#include <stdint.h>

enum { S_LOCKED, S_SETTLE, S_MI, S_MANUAL, S_EVENT, S_ERRP, S_HOLD, S_COUNT };

typedef struct {
    uint8_t manual;            /* 0: MI decides, 1: arrow keys from the PC (fallback / ErrP calibration) */
    uint8_t flip_pct;          /* deliberate wrong moves, % of decisions (MI or key); 0 = none: the
                                  * only wrong moves are the MI decoder's own */
    uint16_t settle_ms;        /* after START, before the first MI window */
    uint16_t mi_ms;            /* each cycle: wait this long, then score the newest 2 s (>= 2000) */
    uint16_t hold_ms;          /* after the verdict, before the next cycle */
    uint16_t event_timeout_ms; /* no feedback index from the PC in time -> no verdict, undo */
    uint16_t step_deg_x10;     /* motor turn per decision, 0.1 degree units */
    uint16_t steps_per_rev;    /* half-steps per output revolution (28BYJ-48: 4096) */
    float veto;                /* P(error) >= veto -> step back */
    float mi_min_p;            /* MI below this confidence -> no move this cycle (0 = always move) */
} loop_cfg;

void loop_init(void);
void loop_set(const loop_cfg *c);
const loop_cfg *loop_get(void);
int loop_start(const char *src);       /* 0 ok, -1 a model is missing, -2 no EEG stream */
void loop_stop(const char *why);
void loop_poll(uint32_t now_ms);
int loop_event(uint32_t seq, uint32_t index);   /* 0 ok, <0 rejected */
int loop_manual(int dir);              /* 1 left, 2 right; 0 ok, <0 not waiting for a key */
int loop_state(void);
const char *loop_state_name(int s);
#endif
