#ifndef EEG_PIPELINE_H
#define EEG_PIPELINE_H
#include <stdint.h>
#define EEG_RING 768U
void eeg_reset(void);
int eeg_push(uint32_t index,const float x[8]);
uint32_t eeg_count(void);
int eeg_errp(uint32_t event,float out[78],float *p,int *label);
int eeg_mi_at(uint32_t end,float out[54],float p[3],int *label);
int eeg_mi(float out[54],float p[3],int *label);
int eeg_filtered(uint32_t index,int mi,float out[8]);
int errp_features(const float epoch[250][8],float out[78]);
int mi_features(const float epoch[500][8],float out[54]);
#endif
