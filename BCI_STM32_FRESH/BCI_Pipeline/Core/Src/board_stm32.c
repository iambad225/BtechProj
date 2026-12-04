/* board.h for STM32F4 (NUCLEO-F446ZE, STM32F407 Discovery) on the CubeMX HAL. */
#include "board.h"
#include "board_config.h"
#include "bci_app.h"
#include "main.h"
#include "usb_device.h"
#include "usbd_cdc.h"
#include "usbd_cdc_if.h"

extern USBD_HandleTypeDef hUsbDeviceFS;
extern TIM_HandleTypeDef BCI_TICK_TIM;
#if BCI_HAS_EMG_UART
extern UART_HandleTypeDef BCI_EMG_UART;
static uint8_t emg_rx;
#endif
static uint32_t rng;

const char *board_name(void)
{
#if defined(STM32F446xx)
    return "F446ZE";
#elif defined(STM32F407xx)
    return "F407DISCO";
#else
    return "STM32F4";
#endif
}

uint32_t board_millis(void) { return HAL_GetTick(); }
uint32_t board_cycles(void) { return DWT->CYCCNT; }
uint32_t board_cycles_per_us(void) { uint32_t c = SystemCoreClock / 1000000U; return c ? c : 1; }

void board_start(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;       /* cycle counter for decoder timing */
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    HAL_TIM_Base_Start_IT(&BCI_TICK_TIM);
#if BCI_HAS_EMG_UART
    HAL_UART_Receive_IT(&BCI_EMG_UART, &emg_rx, 1);
#endif
}

void board_coils(uint8_t p)
{
#ifdef STEP_IN1_Pin
    HAL_GPIO_WritePin(STEP_IN1_GPIO_Port, STEP_IN1_Pin, (p & 1) ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(STEP_IN2_GPIO_Port, STEP_IN2_Pin, (p & 2) ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(STEP_IN3_GPIO_Port, STEP_IN3_Pin, (p & 4) ? GPIO_PIN_SET : GPIO_PIN_RESET);
    HAL_GPIO_WritePin(STEP_IN4_GPIO_Port, STEP_IN4_Pin, (p & 8) ? GPIO_PIN_SET : GPIO_PIN_RESET);
#else
    (void)p;                     /* no STEP_IN1..4 labels in CubeMX: motor disabled */
#endif
}

void board_led(int on)
{
#ifdef LED_STATUS_Pin
    HAL_GPIO_WritePin(LED_STATUS_GPIO_Port, LED_STATUS_Pin, on ? GPIO_PIN_SET : GPIO_PIN_RESET);
#else
    HAL_GPIO_WritePin(BCI_LED_PORT, BCI_LED_PIN, on ? GPIO_PIN_SET : GPIO_PIN_RESET);
#endif
}

int board_usb_ready(void)
{
    USBD_CDC_HandleTypeDef *h = (USBD_CDC_HandleTypeDef *)hUsbDeviceFS.pClassData;
    return h && hUsbDeviceFS.dev_state == USBD_STATE_CONFIGURED && h->TxState == 0;
}

int board_usb_send(const uint8_t *buf, uint16_t n)
{
    return CDC_Transmit_FS((uint8_t *)buf, n) == USBD_OK ? 0 : -1;
}

uint32_t board_random(void)
{
    if (!rng) rng = DWT->CYCCNT | 1U;
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}

void board_irq_off(void) { __disable_irq(); }
void board_irq_on(void) { __enable_irq(); }

/* ---- interrupt callbacks ---- */
void board_on_timer(TIM_HandleTypeDef *htim)
{
    if (htim == &BCI_TICK_TIM) bci_app_tick();
}

void board_on_uart_rx(UART_HandleTypeDef *huart)
{
#if BCI_HAS_EMG_UART
    if (huart == &BCI_EMG_UART) {
        bci_app_emg_byte(emg_rx);
        HAL_UART_Receive_IT(&BCI_EMG_UART, &emg_rx, 1);
    }
#else
    (void)huart;
#endif
}

void board_on_uart_error(UART_HandleTypeDef *huart)
{
#if BCI_HAS_EMG_UART
    if (huart == &BCI_EMG_UART) HAL_UART_Receive_IT(&BCI_EMG_UART, &emg_rx, 1);   /* re-arm after an overrun */
#else
    (void)huart;
#endif
}

#if !BCI_OWN_HAL_CALLBACKS
void HAL_TIM_PeriodElapsedCallback(TIM_HandleTypeDef *htim) { board_on_timer(htim); }
void HAL_UART_RxCpltCallback(UART_HandleTypeDef *huart) { board_on_uart_rx(huart); }
void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart) { board_on_uart_error(huart); }
#endif
