#ifndef BCI_CONTROLLER_H
#define BCI_CONTROLLER_H
#include <stdint.h>
/* Experimental software gate; not a safety-certified interlock. */
#define BCI_ENABLE_PWM 0 /* Enable only after all bench checks and safe power wiring. */
#define BCI_GATE_TIMEOUT 500U
#define BCI_SETTLE_MS 2000U
#define BCI_SETTLE_SAMPLES 500U
#define BCI_MI_SAMPLES 500U
#define BCI_REST_MS 1250U
#define BCI_REST_SAMPLES 313U
#define BCI_MI_CONFIDENCE 0.70f /* provisional, tune with held-out EEG */
#define BCI_ERRP_THRESHOLD 0.50f /* matches trained classifier decision */
enum {BCI_LOCKED, BCI_CLENCH, BCI_SETTLE, BCI_READY, BCI_MI, BCI_FEEDBACK, BCI_REST};
void bci_reset(void);
void bci_gate(uint32_t now,uint32_t samples,int valid,int clench);
void bci_poll(uint32_t now);
void bci_samples(uint32_t now,uint32_t samples);
int bci_go(uint32_t now,uint32_t samples,uint32_t event);
int bci_mi_due(uint32_t now,uint32_t samples);
uint32_t bci_mi_end(void);
int bci_accept_mi(uint32_t now,uint32_t samples,int label,float confidence);
int bci_feedback(uint32_t now,uint32_t samples,uint32_t event,int err,float prob);
int bci_direction(void);
int bci_state(void);
uint32_t bci_move_index(void);
#endif
