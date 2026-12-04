#include <stdint.h>
typedef struct {void *pClassData; int dev_state;} USBD_HandleTypeDef;
extern USBD_HandleTypeDef hUsbDeviceFS;
#define USBD_STATE_CONFIGURED 3
#define USBD_OK 0
