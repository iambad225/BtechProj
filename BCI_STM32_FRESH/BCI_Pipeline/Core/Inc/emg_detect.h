/* Wrist-clench detector on one EMG channel: 1 clench = START, 2 clenches close together = STOP.
 * High-pass (removes the amplifier's DC level), rectify, low-pass envelope, then on/off thresholds
 * with hysteresis. Thresholds come from the GUI's calibration (CFG0). */
#ifndef EMG_DETECT_H
#define EMG_DETECT_H
#include <stdint.h>

#define EMG_NONE   0
#define EMG_SINGLE 1
#define EMG_DOUBLE 2

typedef struct {
    float fs;             /* EMG sample rate (Hz) */
    float on, off;        /* envelope thresholds, off < on, in the input's units */
    uint16_t min_on_ms;   /* time above "on" (not dropping below "off") that makes a clench */
    uint16_t double_ms;   /* a second clench starting within this time after the first ends = double */
} emg_params;

void emg_config(const emg_params *p);
void emg_reset(void);
/* Feed one sample; returns EMG_SINGLE / EMG_DOUBLE when a pattern completes, else EMG_NONE.
 * A single is only reported once the double window has passed without a second clench. */
int emg_push(float x);
float emg_envelope(void);
int emg_active(void);     /* envelope currently above threshold (with hysteresis) */
#endif
