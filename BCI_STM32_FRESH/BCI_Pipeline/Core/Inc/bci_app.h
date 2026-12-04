/* Entry points for the CubeMX project (see README.md, "Hooks"):
 *   main.c, USER CODE 2:          bci_app_init();
 *   main.c, USER CODE 3 (loop):   bci_app_poll();
 *   usbd_cdc_if.c CDC_Receive_FS: bci_app_usb_rx(Buf, *Len);   (before the re-arm)
 *   10 kHz timer interrupt:       bci_app_tick();
 *   EMG UART byte received:       bci_app_emg_byte(b); */
#ifndef BCI_APP_H
#define BCI_APP_H
#include <stdint.h>

void bci_app_init(void);
void bci_app_poll(void);
void bci_app_tick(void);
void bci_app_usb_rx(const uint8_t *data, uint32_t n);
void bci_app_emg_byte(uint8_t b);
#endif
