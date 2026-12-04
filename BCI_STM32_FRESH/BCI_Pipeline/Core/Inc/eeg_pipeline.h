/* Continuous causal filtering of the streamed EEG into two rings (ErrP 1-10 Hz, MI 8-30 Hz) and the
 * two decoders. From TRIAL3 (Nihar Joshi); MI is now biopipe's left/right model (tangent space
 * + linear classifier) and both decoders read their parameters from the model store. */
#ifndef EEG_PIPELINE_H
#define EEG_PIPELINE_H
#include "bci_config.h"

#define EEG_BAND_ERRP 0
#define EEG_BAND_MI   1

void eeg_reset(void);
/* Samples must arrive in order from index 0; a gap or a non-finite value faults the stream
 * until eeg_reset(). Returns 0, -1 (gap / already faulted) or -2 (bad value). */
int eeg_push(uint32_t index, const float x[BCI_NCH]);
uint32_t eeg_count(void);
int eeg_ok(void);
int eeg_filtered(uint32_t index, int band, float out[BCI_NCH]);
/* ErrP epoch -0.2..+0.8 s around sample ``event`` (needs samples up to event + 199).
 * Returns 0 and P(error), -1 window not available, -2 maths, -3 no model. */
int eeg_errp(uint32_t event, float *p_error);
/* MI on the 2 s window ending just before sample ``end``: p_left, p_right. Same return codes. */
int eeg_mi(uint32_t end, float *p_left, float *p_right);
/* Features of the last successful call (parity tests). */
const float *eeg_last_features(int band, unsigned *n);
#endif
