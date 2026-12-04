#ifndef EEG_MATH_H
#define EEG_MATH_H
#include <stdint.h>
/* Input is row-major, n samples by d channels, d <= 12. */
int eeg_covariance(const float *x,int n,int d,double *c);
int eeg_tangent(const double *c,const double *ref,int d,double *out);
#endif
