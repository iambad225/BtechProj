#include "errp_inference.h"
#include "errp_weights.h"
#include <math.h>

int errp_predict(const float features[78], float *p_error)
{
    float score = errp_bias;
    for (int i = 0; i < ERRP_FEATURES; ++i)
        score += errp_coef[i] * features[i];

    /* numerically stable logistic sigmoid */
    float p;
    if (score >= 0.0f) {
        float z = expf(-score);
        p = 1.0f / (1.0f + z);
    } else {
        float z = expf(score);
        p = z / (1.0f + z);
    }
    if (p_error) *p_error = p;
    return p >= 0.5f ? 1 : 0;  /* 0=correct, 1=error */
}
