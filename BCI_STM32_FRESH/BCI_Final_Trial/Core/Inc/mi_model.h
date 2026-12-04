#ifndef MI_MODEL_H
#define MI_MODEL_H
#define MI_FEATURES 54
/* returns 0=rest, 1=left, 2=right, or -1 if invalid/untrained */
int mi_predict(const float x[MI_FEATURES],float p[3]);
const char *mi_model_id(void);
#endif
