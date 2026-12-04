/* What the application needs from the board. board_stm32.c implements it with the CubeMX HAL for
 * both NUCLEO-F446ZE and STM32F407 Discovery; Host/host_board.c implements it for the PC build
 * used by the tests and the GUI's virtual STM32. */
#ifndef BOARD_H
#define BOARD_H
#include <stdint.h>

const char *board_name(void);
uint32_t board_millis(void);          /* ms since reset */
uint32_t board_cycles(void);          /* free-running CPU cycle counter (DWT); differences are wrap-safe */
uint32_t board_cycles_per_us(void);
void board_start(void);               /* start the stepper tick timer and the EMG UART */
void board_coils(uint8_t pattern);    /* bit0..bit3 -> ULN2003 IN1..IN4 */
void board_led(int on);
int board_usb_ready(void);            /* host connected and the previous transmit finished */
int board_usb_send(const uint8_t *buf, uint16_t n);   /* 0 = accepted */
uint32_t board_random(void);
void board_irq_off(void);
void board_irq_on(void);
#endif
