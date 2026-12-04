/* Ledoit-Wolf covariance and Riemannian tangent space. From TRIAL3 (Nihar Joshi), made precision-
 * generic (bci_real) and with the Jacobi tolerance tied to the precision: TRIAL3's 1e-14 can never
 * be met in float, so a float build would always report "not converged". */
#include "eeg_math.h"
#include <string.h>

int eeg_covariance(const float *x, int n, int d, bci_real *c)
{
    if (n < 2 || d < 1 || d > 12) return -1;
    bci_real mean[12] = {0}, z[12], m4 = 0, mu = 0, csq = 0;
    memset(c, 0, (size_t)d * d * sizeof(bci_real));
    for (int t = 0; t < n; t++)
        for (int i = 0; i < d; i++) mean[i] += x[t * d + i];
    for (int i = 0; i < d; i++) mean[i] /= n;
    for (int t = 0; t < n; t++) {
        bci_real norm = 0;
        for (int i = 0; i < d; i++) { z[i] = x[t * d + i] - mean[i]; norm += z[i] * z[i]; }
        m4 += norm * norm;
        for (int i = 0; i < d; i++)
            for (int j = i; j < d; j++) c[i * d + j] += z[i] * z[j];
    }
    for (int i = 0; i < d; i++)
        for (int j = i; j < d; j++) { c[i * d + j] /= n; c[j * d + i] = c[i * d + j]; }
    for (int i = 0; i < d; i++) mu += c[i * d + i];
    mu /= d;
    for (int i = 0; i < d * d; i++) csq += c[i] * c[i];
    bci_real delta = (csq - d * mu * mu) / d, beta = (m4 / n - csq) / (d * n);
    bci_real shrink = delta > 0 ? R_FMIN(R_FMAX(beta / delta, 0), 1) : 0;
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++) c[i * d + j] = (1 - shrink) * c[i * d + j] + (i == j ? shrink * mu : 0);
    return 0;
}

/* Cyclic Jacobi eigen-solver of the whitened covariance, then the matrix log. */
int eeg_tangent(const bci_real *c, const float *ref, int d, bci_real *out)
{
    if (d < 1 || d > 12) return -1;
    bci_real a[144], tmp[144], v[144], ev[12];
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++) {
            bci_real s = 0;
            for (int k = 0; k < d; k++) s += (bci_real)ref[i * d + k] * c[k * d + j];
            tmp[i * d + j] = s;
        }
    for (int i = 0; i < d; i++)
        for (int j = 0; j < d; j++) {
            bci_real s = 0;
            for (int k = 0; k < d; k++) s += tmp[i * d + k] * (bci_real)ref[k * d + j];
            a[i * d + j] = s; v[i * d + j] = (i == j);
        }
    for (int i = 0; i < d; i++)
        for (int j = i + 1; j < d; j++) a[i * d + j] = a[j * d + i] = (a[i * d + j] + a[j * d + i]) * (bci_real)0.5;
    int converged = 0;
    for (int sweep = 0; sweep < 50; sweep++) {
        bci_real off = 0, scale = 0;
        for (int i = 0; i < d; i++) {
            scale = R_FMAX(scale, R_FABS(a[i * d + i]));
            for (int j = i + 1; j < d; j++) off = R_FMAX(off, R_FABS(a[i * d + j]));
        }
        if (off <= BCI_JACOBI_TOL * R_FMAX(scale, (bci_real)1e-20)) { converged = 1; break; }
        for (int i = 0; i < d; i++)
            for (int j = i + 1; j < d; j++) {
                bci_real b = a[i * d + j];
                if (R_FABS(b) <= BCI_JACOBI_SKIP * R_FMAX(scale, (bci_real)1e-20)) continue;
                bci_real tau = (a[j * d + j] - a[i * d + i]) / (2 * b);
                bci_real t = R_COPYSIGN((bci_real)1, tau) / (R_FABS(tau) + R_HYPOT((bci_real)1, tau));
                bci_real co = 1 / R_SQRT(1 + t * t), si = t * co;
                a[i * d + i] -= t * b; a[j * d + j] += t * b; a[i * d + j] = a[j * d + i] = 0;
                for (int k = 0; k < d; k++) {
                    if (k != i && k != j) {
                        bci_real u = a[k * d + i], w = a[k * d + j];
                        a[k * d + i] = a[i * d + k] = co * u - si * w;
                        a[k * d + j] = a[j * d + k] = si * u + co * w;
                    }
                    bci_real u = v[k * d + i], w = v[k * d + j];
                    v[k * d + i] = co * u - si * w; v[k * d + j] = si * u + co * w;
                }
            }
    }
    if (!converged) return -2;
    for (int k = 0; k < d; k++) {
        if (!isfinite(a[k * d + k])) return -3;
        ev[k] = R_LOG(R_FMAX(a[k * d + k], (bci_real)1e-12));
    }
    int q = 0;
    const bci_real r2 = R_SQRT((bci_real)2);
    for (int i = 0; i < d; i++)
        for (int j = i; j < d; j++) {
            bci_real s = 0;
            for (int k = 0; k < d; k++) s += v[i * d + k] * ev[k] * v[j * d + k];
            out[q++] = s * (i == j ? 1 : r2);
        }
    return 0;
}
