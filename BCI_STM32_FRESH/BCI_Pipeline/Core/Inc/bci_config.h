/* BCI pipeline firmware: fixed sizes and the maths precision switch.
 * Builds on Nihar Joshi's TRIAL3 (branch stm32-mi-errp). The PC streams raw EEG; filtering, the MI
 * and ErrP decoders, the loop controller, EMG start/stop and the stepper run here. */
#ifndef BCI_CONFIG_H
#define BCI_CONFIG_H
#include <stdint.h>
#include <math.h>

#define BCI_FW_NAME   "PIPE1"
#define BCI_FS        250U    /* EEG samples per second (Cyton) */
#define BCI_NCH       8U      /* EEG channels, in the models' electrode order */
#define BCI_RING      768U    /* filtered samples kept per band (3.07 s) */

#define BCI_MI_WIN    500U    /* MI window: the newest 2 s */
#define BCI_MI_FEAT   36U     /* tangent space of the 8 x 8 covariance */

#define BCI_EP_PRE    50U     /* ErrP epoch: 0.2 s before the feedback onset ... */
#define BCI_EP_POST   200U    /* ... to 0.8 s after it (the user's fixed -0.2..+0.8 s) */
#define BCI_EP_LEN    (BCI_EP_PRE + BCI_EP_POST)
#define BCI_EP_FILT   4U      /* xDAWN filters (2 per class) */
#define BCI_EP_PROTO  8U      /* prototype rows (2 classes x 4 filters) */
#define BCI_EP_DIM    (BCI_EP_PROTO + BCI_EP_FILT)   /* 12 */
#define BCI_EP_FEAT   78U     /* tangent space of the 12 x 12 covariance */

/* Decoder maths precision. Default: float, on the Cortex-M4F's single-precision FPU.
 * -DBCI_MATH_F64: double (software-emulated on the M4; kept for comparison). On real recordings
 * (Tests/test_parity_real.py) both give the same P(error) / P(right) as biopipe to < 1e-3 and the
 * same decisions, provided the filters stay in double (bci_filt below). */
#ifndef BCI_MATH_F64
typedef float bci_real;
#define R_LOG(x)      logf(x)
#define R_SQRT(x)     sqrtf(x)
#define R_FABS(x)     fabsf(x)
#define R_FMAX(a, b)  fmaxf(a, b)
#define R_FMIN(a, b)  fminf(a, b)
#define R_HYPOT(a, b) hypotf(a, b)
#define R_COPYSIGN(a, b) copysignf(a, b)
#define R_EXP(x)      expf(x)
#define BCI_JACOBI_TOL  1e-6f   /* off-diagonal / largest diagonal at convergence */
#define BCI_JACOBI_SKIP 1e-9f
#define BCI_MATH_NAME "f32"
#else
typedef double bci_real;
#define R_LOG(x)      log(x)
#define R_SQRT(x)     sqrt(x)
#define R_FABS(x)     fabs(x)
#define R_FMAX(a, b)  fmax(a, b)
#define R_FMIN(a, b)  fmin(a, b)
#define R_HYPOT(a, b) hypot(a, b)
#define R_COPYSIGN(a, b) copysign(a, b)
#define R_EXP(x)      exp(x)
#define BCI_JACOBI_TOL  1e-14
#define BCI_JACOBI_SKIP 1e-16
#define BCI_MATH_NAME "f64"
#endif

/* Band-pass filter state. The 1-10 Hz filter's poles sit close to z = 1, where float rounding is
 * amplified ~10^4 times (measured on real data: errors of 10% of the signal RMS). The filters
 * therefore stay in double on every build (~4% of a 168 MHz M4 at 250 Hz x 8 ch x 2 bands);
 * -DBCI_FILTER_F32 is only for measuring that. */
#ifdef BCI_FILTER_F32
typedef float bci_filt;
#else
typedef double bci_filt;
#endif

#endif
