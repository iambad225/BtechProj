#include <stdint.h>
#define __DMB() ((void)0)
#define GPIOD 0
#define GPIO_PIN_12 4096
uint32_t HAL_GetTick(void);
void HAL_Delay(uint32_t);
void HAL_GPIO_TogglePin(int,int);
