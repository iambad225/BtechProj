/* Trained model parameters in RAM: uploaded from biopipe over USB (MODB/MODC/MODE frames) or
 * compiled in from bci_model_defaults.h (biopipe/storage/stm32_export.py writes both).
 * Layout = the upload blob byte for byte: all fields 4 bytes, little-endian, no padding. */
#ifndef BCI_MODEL_H
#define BCI_MODEL_H
#include "bci_config.h"

#define BCI_MODEL_MI   1U
#define BCI_MODEL_ERRP 2U
#define BCI_MAGIC_MI   0x31494D42U   /* "BMI1" */
#define BCI_MAGIC_ERRP 0x31504542U   /* "BEP1" */
#define BCI_ID_LEN     16U

typedef struct {               /* biopipe MIModel (riemann) + linear binary classifier */
    uint32_t magic;
    uint32_t class1_right;     /* 1: probability column 1 is the right hand, 0: the left */
    float iref[BCI_NCH * BCI_NCH];
    float w[BCI_MI_FEAT];
    float b;
} bci_mi_params;               /* 412 bytes */

typedef struct {               /* biopipe ErrPModel (xdawn+riemann) + logistic regression */
    uint32_t magic;
    float W[BCI_NCH * BCI_EP_FILT];       /* channels x filters */
    float P[BCI_EP_PROTO * BCI_EP_LEN];   /* prototypes x samples */
    float iref[BCI_EP_DIM * BCI_EP_DIM];
    float w[BCI_EP_FEAT];
    float b;
} bci_errp_params;             /* 9024 bytes */

void bci_model_init(void);
const bci_mi_params *bci_model_mi(void);       /* NULL until a valid model is loaded */
const bci_errp_params *bci_model_errp(void);
const char *bci_model_id(unsigned kind);       /* "none" when empty */
/* Upload: begin -> chunks in order -> end with the CRC-32 of the whole blob. A failed upload
 * leaves that model empty (uploads are only accepted while the loop is locked). */
int bci_model_begin(unsigned kind, uint32_t nbytes, const char id[BCI_ID_LEN]);
int bci_model_chunk(uint32_t offset, const uint8_t *data, uint32_t n);
int bci_model_end(uint32_t crc);
uint32_t bci_crc32(const uint8_t *data, uint32_t n);
#endif
