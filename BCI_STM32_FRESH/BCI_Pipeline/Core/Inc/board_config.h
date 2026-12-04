/* Match these to your CubeMX project (README.md lists the CubeMX settings for both boards). */
#ifndef BOARD_CONFIG_H
#define BOARD_CONFIG_H

/* 10 kHz timer for the stepper (TIM6 on both boards: see README) */
#define BCI_TICK_TIM       htim6

/* UART receiving the isolated EMG digitiser (115200 8N1). 0 = no EMG UART (SPACE start/stop only).
 * NUCLEO-F446ZE: USART6, RX = PG9 (Arduino D0).  F407 Discovery: USART2, RX = PA3. */
#define BCI_HAS_EMG_UART   1
#if defined(STM32F407xx)
#define BCI_EMG_UART       huart2
#else
#define BCI_EMG_UART       huart6
#endif

/* Stepper coils: give the four GPIO outputs the CubeMX user labels STEP_IN1 .. STEP_IN4.
 * Status LED: label LED_STATUS, otherwise the board's own LED below is used. */
#if defined(STM32F407xx)
#define BCI_LED_PORT GPIOD          /* LD4 (green) */
#define BCI_LED_PIN  GPIO_PIN_12
#else
#define BCI_LED_PORT GPIOB          /* NUCLEO-144 LD1 (green) */
#define BCI_LED_PIN  GPIO_PIN_0
#endif

/* board_stm32.c defines HAL_TIM_PeriodElapsedCallback, HAL_UART_RxCpltCallback and
 * HAL_UART_ErrorCallback. If main.c already defines one of them (e.g. the HAL time base is a
 * timer), set this to 1 and call board_on_timer() / board_on_uart_rx() / board_on_uart_error()
 * from your own callbacks. */
#define BCI_OWN_HAL_CALLBACKS 0

#endif
