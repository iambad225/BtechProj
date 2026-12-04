#include "bci_loop.h"
#include "bci_config.h"
#include "bci_link.h"
#include "bci_model.h"
#include "eeg_pipeline.h"
#include "stepper.h"
#include "board.h"

static const char *const names[S_COUNT] = {"LOCKED", "SETTLE", "MI", "MANUAL", "EVENT", "ERRP", "HOLD"};
static loop_cfg cfg = {0, 0, 2000, 3000, 1500, 1500, 300, 4096, 0.5f, 0.0f};
static int state = S_LOCKED;
static uint32_t t0_count, t0_ms, seq, move_idx, ev_idx;
static int32_t move_delta;
static uint32_t last_count, last_count_ms;

const char *loop_state_name(int s) { return (s >= 0 && s < S_COUNT) ? names[s] : "?"; }
int loop_state(void) { return state; }
const loop_cfg *loop_get(void) { return &cfg; }

static uint32_t ms_to_samples(uint32_t ms) { return (ms * BCI_FS + 500U) / 1000U; }
static unsigned ppm(float p) { return (unsigned)(fminf(fmaxf(p, 0.0f), 1.0f) * 1000000.0f + 0.5f); }

static void enter(int s, uint32_t now, uint32_t ms)
{
    state = s; t0_count = eeg_count(); t0_ms = now;
    link_line("STATE:s=%s,n=%lu,pos=%ld,ms=%lu", names[s], (unsigned long)t0_count,
              (long)stepper_target(), (unsigned long)ms);
}

void loop_init(void)
{
    state = S_LOCKED; seq = 0; last_count = 0; last_count_ms = board_millis();
}

void loop_set(const loop_cfg *c)
{
    cfg = *c;
    if (cfg.mi_ms < BCI_MI_WIN * 1000U / BCI_FS) cfg.mi_ms = BCI_MI_WIN * 1000U / BCI_FS;
    if (cfg.flip_pct > 100) cfg.flip_pct = 100;
    if (cfg.steps_per_rev == 0) cfg.steps_per_rev = 4096;
    if (!(cfg.veto > 0.0f && cfg.veto <= 1.0f)) cfg.veto = 0.5f;
    if (!(cfg.mi_min_p >= 0.0f && cfg.mi_min_p < 1.0f)) cfg.mi_min_p = 0.0f;
    if (cfg.event_timeout_ms < 200) cfg.event_timeout_ms = 200;
}

int loop_start(const char *src)
{
    if (state != S_LOCKED) return 0;
    if (!bci_model_errp() || (!cfg.manual && !bci_model_mi())) return -1;
    if (!eeg_ok() || board_millis() - last_count_ms > 500U) return -2;
    link_line("START:src=%s", src);
    enter(S_SETTLE, board_millis(), cfg.settle_ms);
    return 0;
}

void loop_stop(const char *why)
{
    if (state == S_LOCKED) return;
    stepper_stop();                                   /* halt the motor where it is */
    link_line("STOP:src=%s,pos=%ld", why, (long)stepper_position());
    enter(S_LOCKED, board_millis(), 0);
}

static int32_t steps_per_move(void)
{
    return (int32_t)(((uint32_t)cfg.step_deg_x10 * cfg.steps_per_rev + 1800U) / 3600U);
}

/* left = clockwise (+), right = anticlockwise (-) */
static void do_move(int dir, int intended, int flipped)
{
    int32_t from = stepper_target();
    move_delta = dir == 1 ? steps_per_move() : -steps_per_move();
    seq++;
    move_idx = eeg_count();
    stepper_move(move_delta);
    link_line("MOVE:seq=%lu,dir=%c,intended=%c,flip=%d,from=%ld,to=%ld,idx=%lu", (unsigned long)seq,
              dir == 1 ? 'L' : 'R', intended == 1 ? 'L' : intended == 2 ? 'R' : '-', flipped,
              (long)from, (long)(from + move_delta), (unsigned long)move_idx);
    enter(S_EVENT, board_millis(), cfg.event_timeout_ms);
}

static void verdict(const char *v, float p, uint32_t us, int undo)
{
    if (undo) stepper_move(-move_delta);
    link_line("ERRP:seq=%lu,p=%u,verdict=%s,ev=%lu,us=%lu,pos=%ld", (unsigned long)seq, ppm(p), v,
              (unsigned long)ev_idx, (unsigned long)us, (long)stepper_target());
    enter(S_HOLD, board_millis(), cfg.hold_ms);
}

int loop_event(uint32_t s, uint32_t index)
{
    if (state != S_EVENT || s != seq) return -1;
    /* the PC's stream clock puts the onset a little after the MCU's sample count at the move */
    if (index < BCI_EP_PRE || index + 25U < move_idx || index > move_idx + 500U) {
        ev_idx = index;
        link_line("ERR:EVENT_OUT_OF_RANGE,seq=%lu,ev=%lu,move=%lu", (unsigned long)s,
                  (unsigned long)index, (unsigned long)move_idx);
        verdict("none", 0.0f, 0, 1);
        return -2;
    }
    ev_idx = index;
    enter(S_ERRP, board_millis(), 0);
    return 0;
}

/* deliberate wrong move: only when the GUI asks for it (flip_pct > 0) */
static int flip(void)
{
    return cfg.flip_pct && (int)(board_random() % 100U) < cfg.flip_pct;
}

int loop_manual(int dir)
{
    if (state != S_MANUAL || (dir != 1 && dir != 2)) return -1;
    int flipped = flip();
    do_move(flipped ? 3 - dir : dir, dir, flipped);
    return 0;
}

void loop_poll(uint32_t now)
{
    uint32_t n = eeg_count();
    if (n != last_count) { last_count = n; last_count_ms = now; }
    if (state == S_LOCKED) return;
    if (!eeg_ok()) { loop_stop("stream_fault"); return; }
    if (now - last_count_ms > 500U) { loop_stop("eeg_stale"); return; }
    uint32_t elapsed = n - t0_count;

    switch (state) {
    case S_SETTLE:
        if (elapsed >= ms_to_samples(cfg.settle_ms)) {
            if (cfg.manual) enter(S_MANUAL, now, 0);
            else enter(S_MI, now, cfg.mi_ms);
        }
        break;
    case S_MI:
        if (elapsed >= ms_to_samples(cfg.mi_ms) && n >= BCI_MI_WIN) {
            float pl = 0, pr = 0;
            uint32_t t = board_cycles();
            int rc = eeg_mi(n, &pl, &pr);
            uint32_t us = (board_cycles() - t) / board_cycles_per_us();
            if (rc) { link_line("ERR:MI_%d", -rc); loop_stop("mi_error"); return; }
            int dir = pr > pl ? 2 : 1;
            float p = dir == 2 ? pr : pl;
            int go = p >= cfg.mi_min_p;
            link_line("MI:seq=%lu,side=%c,pl=%u,pr=%u,end=%lu,us=%lu,move=%d", (unsigned long)(seq + 1),
                      dir == 1 ? 'L' : 'R', ppm(pl), ppm(pr), (unsigned long)n, (unsigned long)us, go);
            if (go) {
                int flipped = flip();
                do_move(flipped ? 3 - dir : dir, dir, flipped);
            }
            else enter(S_HOLD, now, cfg.hold_ms);
        }
        break;
    case S_EVENT:
        if (now - t0_ms > cfg.event_timeout_ms) { ev_idx = 0; verdict("none", 0.0f, 0, 1); }
        break;
    case S_ERRP:
        if (n >= ev_idx + BCI_EP_POST) {
            float p = 0;
            uint32_t t = board_cycles();
            int rc = eeg_errp(ev_idx, &p);
            uint32_t us = (board_cycles() - t) / board_cycles_per_us();
            if (rc) { link_line("ERR:ERRP_%d", -rc); verdict("none", 0.0f, us, 1); }
            else if (p >= cfg.veto) verdict("veto", p, us, 1);
            else verdict("keep", p, us, 0);
        } else if (now - t0_ms > 4000U) {             /* the epoch never completed */
            verdict("none", 0.0f, 0, 1);
        }
        break;
    case S_HOLD:
        if (elapsed >= ms_to_samples(cfg.hold_ms) && !stepper_busy()) {
            if (cfg.manual) enter(S_MANUAL, now, 0);
            else enter(S_MI, now, cfg.mi_ms);
        }
        break;
    default:
        break;
    }
}
