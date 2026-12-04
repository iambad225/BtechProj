#include "emg_detect.h"
#include <math.h>

#define HP_HZ  20.0f      /* EMG energy is above ~20 Hz; this removes DC and movement drift */
#define ENV_HZ 5.0f       /* envelope smoothing */

static emg_params P = {500.0f, 50.0f, 25.0f, 80, 600};
static float hp_a, lp_a, x_prev, hp_y, env;
static int first = 1, above;
static uint32_t on_run, wait_left, min_on, dbl;
enum { IDLE, ONE_ON, ONE_WAIT, TWO_ON };
static int st;

void emg_config(const emg_params *p)
{
    P = *p;
    if (!(P.fs > 10.0f)) P.fs = 500.0f;
    if (!(P.off < P.on)) P.off = 0.5f * P.on;
    float dt = 1.0f / P.fs;
    float rc = 1.0f / (2.0f * 3.14159265f * HP_HZ);
    hp_a = rc / (rc + dt);
    lp_a = 1.0f - expf(-2.0f * 3.14159265f * ENV_HZ * dt);
    min_on = (uint32_t)(P.min_on_ms * P.fs / 1000.0f + 0.5f);
    if (min_on < 1) min_on = 1;
    dbl = (uint32_t)(P.double_ms * P.fs / 1000.0f + 0.5f);
    emg_reset();
}

void emg_reset(void)
{
    first = 1; above = 0; hp_y = 0; env = 0; on_run = 0; wait_left = 0; st = IDLE;
}

float emg_envelope(void) { return env; }
int emg_active(void) { return above; }

int emg_push(float x)
{
    if (!isfinite(x)) return EMG_NONE;
    if (first) { x_prev = x; first = 0; }
    hp_y = hp_a * (hp_y + x - x_prev);
    x_prev = x;
    env += lp_a * (fabsf(hp_y) - env);

    /* a clench starts once the envelope has spent min_on samples above "on" without dropping
     * below "off" in between (EMG envelopes ripple: a dip between on and off doesn't reset the
     * count), and ends when it falls below "off" */
    int started = 0, ended = 0;
    if (!above) {
        if (env > P.on) on_run++;
        else if (env < P.off) on_run = 0;
        if (on_run >= min_on) { above = 1; started = 1; }
    } else if (env < P.off) {
        above = 0; on_run = 0; ended = 1;
    }

    switch (st) {
    case IDLE:
        if (started) st = ONE_ON;
        break;
    case ONE_ON:
        if (ended) { st = ONE_WAIT; wait_left = dbl; }
        break;
    case ONE_WAIT:
        if (started) { st = TWO_ON; return EMG_DOUBLE; }
        if (wait_left == 0 || --wait_left == 0) { st = IDLE; return EMG_SINGLE; }
        break;
    case TWO_ON:
        if (ended) st = IDLE;     /* the double was reported at its second onset */
        break;
    }
    return EMG_NONE;
}
