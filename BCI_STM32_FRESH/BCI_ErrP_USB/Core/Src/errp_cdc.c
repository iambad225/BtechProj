#include "errp_cdc.h"
#include "errp_inference.h"
#include "usbd_cdc_if.h"
#include "stm32f4xx_hal.h"
#include <string.h>
#include <stdio.h>
#include <math.h>

/* Host message is 'ERPP' followed by 78 float32 values in little-endian form.
   Complete frame = 316 bytes. One-frame mailbox protects the inference loop
   from running inside the high-priority USB receive callback. */
#define N_FEATURES 78U
#define PAYLOAD_BYTES (N_FEATURES * 4U)
static uint8_t rx_frame[PAYLOAD_BYTES];
static volatile uint8_t frame_ready = 0U;
static uint8_t header_pos = 0U;
static uint16_t payload_pos = 0U;
static const uint8_t header[4] = {'E','R','P','P'};

void errp_cdc_feed(const uint8_t *bytes, uint32_t count)
{
    if (frame_ready) return; /* Host sends only one request before reading reply. */
    for (uint32_t i = 0; i < count; i++) {
        uint8_t b = bytes[i];
        if (header_pos < 4U) {
            if (b == header[header_pos]) {
                header_pos++;
            } else {
                header_pos = (b == header[0]) ? 1U : 0U;
            }
            continue;
        }
        rx_frame[payload_pos++] = b;
        if (payload_pos == PAYLOAD_BYTES) {
            frame_ready = 1U;
            header_pos = 0U;
            payload_pos = 0U;
            return;
        }
    }
}

static char usb_tx_buffer[64];
static void send_line(const char *line)
{
    /* CDC_Transmit_FS is asynchronous: persist bytes after this function returns. */
    snprintf(usb_tx_buffer, sizeof(usb_tx_buffer), "%s", line);
    uint32_t start = HAL_GetTick();
    uint16_t n = (uint16_t)strlen(usb_tx_buffer);
    /* USB stack may temporarily be busy. Do not call this in interrupt context. */
    while (CDC_Transmit_FS((uint8_t *)usb_tx_buffer, n) == USBD_BUSY) {
        if ((HAL_GetTick() - start) > 250U) return;
        HAL_Delay(1);
    }
}

void errp_cdc_poll(void)
{
    if (!frame_ready) return;
    float features[N_FEATURES];
    /* USB receive callback cannot overwrite this buffer while frame_ready is set. */
    memcpy(features, rx_frame, sizeof(features));
    frame_ready = 0U;

    for (unsigned i = 0; i < N_FEATURES; i++) {
        if (!isfinite(features[i])) {
            send_line("ERR:NONFINITE\r\n");
            return;
        }
    }
    float p_error = 0.0f;
    int predicted = errp_predict(features, &p_error);
    uint32_t ppm = (uint32_t)(p_error * 1000000.0f + 0.5f);
    char response[64];
    snprintf(response, sizeof(response), "PRED:%d,PPM:%lu\r\n", predicted, (unsigned long)ppm);
    send_line(response);
    HAL_GPIO_TogglePin(GPIOD, GPIO_PIN_12);
}
