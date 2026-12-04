#ifndef EEG_MATH_H
#define EEG_MATH_H
#include "bci_config.h"
/* x: n samples by d channels, row-major, d <= 12. Ledoit-Wolf shrunk covariance (centred), as
 * sklearn.covariance.ledoit_wolf. Returns 0 on success. */
int eeg_covariance(const float *x, int n, int d, bci_real *c);
/* Tangent vector of covariance c at reference R, given iref = R^-1/2 (d x d, row-major):
 * upper triangle of log(iref c iref), off-diagonal terms times sqrt(2) (biopipe tangent_space). */
int eeg_tangent(const bci_real *c, const float *iref, int d, bci_real *out);
#endif
