#include "eeg_pipeline.h"
#include "eeg_math.h"
#include "bci_filters.h"
#include "bci_model.h"
#include <string.h>

/* Filtered samples, stored as float (TRIAL3 did the same). Band 0 = ErrP, 1 = MI. */
static float ring[2][BCI_RING][BCI_NCH];
static bci_filt zs[2][BCI_SOS_N][BCI_NCH][2];   /* transposed direct form II state per section */
static float offset[BCI_NCH];                    /* first sample of the stream, per channel */
static uint32_t count;
static int ok = 1;

/* The MI window and the ErrP epoch are never needed at the same time: share the memory. */
static union {
    struct { float x[BCI_EP_LEN][BCI_NCH]; float aug[BCI_EP_LEN][BCI_EP_DIM]; } ep;
    float mi[BCI_MI_WIN][BCI_NCH];
} work;
static float feat_ep[BCI_EP_FEAT], feat_mi[BCI_MI_FEAT];

void eeg_reset(void)
{
    count = 0; ok = 1;
    memset(zs, 0, sizeof zs);
}

uint32_t eeg_count(void) { return count; }
int eeg_ok(void) { return ok; }

/* biopipe starts each filter in steady state for the first sample (sosfilt_zi * x0). Because the
 * band-pass has zero gain at DC, that equals filtering x - x0 from a zero state; subtracting the
 * Cyton's large DC offset first also keeps the float build accurate. */
int eeg_push(uint32_t index, const float x[BCI_NCH])
{
    if (!ok || index != count || count == UINT32_MAX) { ok = 0; return -1; }
    for (unsigned ch = 0; ch < BCI_NCH; ch++)
        if (!isfinite(x[ch])) { ok = 0; return -2; }
    if (count == 0) memcpy(offset, x, sizeof offset);
    for (int band = 0; band < 2; band++) {
        const double (*sos)[6] = band ? bci_sos_mi : bci_sos_errp;
        for (unsigned ch = 0; ch < BCI_NCH; ch++) {
            bci_filt z = (bci_filt)x[ch] - (bci_filt)offset[ch];
            for (unsigned k = 0; k < BCI_SOS_N; k++) {
                bci_filt *s = zs[band][k][ch];
                bci_filt y = (bci_filt)sos[k][0] * z + s[0];
                s[0] = (bci_filt)sos[k][1] * z - (bci_filt)sos[k][4] * y + s[1];
                s[1] = (bci_filt)sos[k][2] * z - (bci_filt)sos[k][5] * y;
                z = y;
            }
            if (!isfinite(z) || z > (bci_filt)1e12 || z < (bci_filt)-1e12) { ok = 0; return -2; }
            ring[band][count % BCI_RING][ch] = (float)z;
        }
    }
    count++;
    return 0;
}

int eeg_filtered(uint32_t index, int band, float out[BCI_NCH])
{
    if (band < 0 || band > 1 || index >= count || count - index > BCI_RING) return -1;
    memcpy(out, ring[band][index % BCI_RING], sizeof(float) * BCI_NCH);
    return 0;
}

static int copy_window(int band, uint32_t first, uint32_t n, float (*dst)[BCI_NCH])
{
    if (first + n > count || count - first > BCI_RING) return -1;
    for (uint32_t t = 0; t < n; t++) memcpy(dst[t], ring[band][(first + t) % BCI_RING], sizeof(float) * BCI_NCH);
    return 0;
}

static float sigmoid(bci_real s)
{
    if (s >= 0) { bci_real z = R_EXP(-s); return (float)(1 / (1 + z)); }
    bci_real z = R_EXP(s);
    return (float)(z / (1 + z));
}

int eeg_errp(uint32_t event, float *p_error)
{
    const bci_errp_params *m = bci_model_errp();
    if (!m) return -3;
    if (!ok || event < BCI_EP_PRE || event > UINT32_MAX - BCI_EP_POST) return -1;
    if (copy_window(EEG_BAND_ERRP, event - BCI_EP_PRE, BCI_EP_LEN, work.ep.x)) return -1;
    /* baseline: mean of the 0.2 s before the event */
    bci_real mean[BCI_NCH] = {0};
    for (unsigned t = 0; t < BCI_EP_PRE; t++)
        for (unsigned k = 0; k < BCI_NCH; k++) mean[k] += work.ep.x[t][k];
    for (unsigned k = 0; k < BCI_NCH; k++) mean[k] /= BCI_EP_PRE;
    /* stack the class prototypes over the xDAWN-filtered epoch */
    for (unsigned t = 0; t < BCI_EP_LEN; t++) {
        for (unsigned k = 0; k < BCI_EP_PROTO; k++) work.ep.aug[t][k] = m->P[k * BCI_EP_LEN + t];
        for (unsigned j = 0; j < BCI_EP_FILT; j++) {
            bci_real s = 0;
            for (unsigned k = 0; k < BCI_NCH; k++) s += (work.ep.x[t][k] - mean[k]) * (bci_real)m->W[k * BCI_EP_FILT + j];
            work.ep.aug[t][BCI_EP_PROTO + j] = (float)s;
        }
    }
    bci_real c[BCI_EP_DIM * BCI_EP_DIM], f[BCI_EP_FEAT];
    if (eeg_covariance(&work.ep.aug[0][0], BCI_EP_LEN, BCI_EP_DIM, c) || eeg_tangent(c, m->iref, BCI_EP_DIM, f)) return -2;
    bci_real score = m->b;
    for (unsigned i = 0; i < BCI_EP_FEAT; i++) {
        if (!isfinite(f[i])) return -2;
        feat_ep[i] = (float)f[i];
        score += (bci_real)m->w[i] * f[i];
    }
    *p_error = sigmoid(score);
    return 0;
}

int eeg_mi(uint32_t end, float *p_left, float *p_right)
{
    const bci_mi_params *m = bci_model_mi();
    if (!m) return -3;
    if (!ok || end < BCI_MI_WIN) return -1;
    if (copy_window(EEG_BAND_MI, end - BCI_MI_WIN, BCI_MI_WIN, work.mi)) return -1;
    bci_real c[BCI_NCH * BCI_NCH], f[BCI_MI_FEAT];
    if (eeg_covariance(&work.mi[0][0], BCI_MI_WIN, BCI_NCH, c) || eeg_tangent(c, m->iref, BCI_NCH, f)) return -2;
    bci_real score = m->b;
    for (unsigned i = 0; i < BCI_MI_FEAT; i++) {
        if (!isfinite(f[i])) return -2;
        feat_mi[i] = (float)f[i];
        score += (bci_real)m->w[i] * f[i];
    }
    float p1 = sigmoid(score);                 /* probability of class column 1 */
    *p_right = m->class1_right ? p1 : 1 - p1;
    *p_left = 1 - *p_right;
    return 0;
}

const float *eeg_last_features(int band, unsigned *n)
{
    if (band == EEG_BAND_ERRP) { *n = BCI_EP_FEAT; return feat_ep; }
    *n = BCI_MI_FEAT; return feat_mi;
}
