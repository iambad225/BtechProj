/* EMG digitiser for the PIPE1 STM32 pipeline: ESP32 + an analog EXG / EMG board (e.g. BioAmp EXG
 * Pill) on the forearm wrist flexors, sampled at 500 Hz. The clench detector runs on the STM32;
 * this node only digitises.
 *
 * SAFETY: the node touching the body must be battery powered and must have no wired path to
 * mains-powered equipment (PC, USB hub, charger, scope). Program it, unplug USB, then attach
 * electrodes. Two outputs (choose one below):
 *
 *   OUT_UDP  (default) Wi-Fi to the PC (port 4211); biopipe forwards the samples to the STM32 over
 *            USB (EMGI). Wireless = no galvanic path: nothing else to add.
 *   OUT_UART wired to the STM32's EMG UART (F446ZE: USART6 RX = PG9 / D0; F407: USART2 RX = PA3),
 *            115200 8N1, frames A5 5A seq lo hi chk (chk = seq ^ lo ^ hi). ONLY through a digital
 *            isolator (e.g. ISO7721 / ADuM1201) powered on the battery side by this node and on the
 *            STM32 side by the STM32, with no shared ground.
 *
 * Not a medical device or a safety-rated interlock. Classic ESP32, ADC1 pin; verify the EXG
 * board's output stays inside the ADC range.
 */
#include <WiFi.h>
#include <WiFiUdp.h>

#define OUT_UDP  1
#define OUT_UART 0

const int ADC_PIN = 34;                   /* ADC1 (works with Wi-Fi on) */
const uint32_t FS = 500;                  /* samples per second: set "EMG Hz" in the GUI to match */

#if OUT_UDP
const char *SSID = "YOUR_WIFI_SSID", *PASSWORD = "YOUR_WIFI_PASSWORD";
IPAddress pc(192, 168, 1, 100);           /* the PC running biopipe */
const uint16_t PORT = 4211;
const int PER_PACKET = 25;                /* 50 ms per packet */
WiFiUDP udp;
uint8_t pkt[8 + 2 * PER_PACKET];
int npkt = 0;
uint32_t pseq = 0;
#endif
#if OUT_UART
const int UART_TX = 17;                   /* Serial2 TX -> isolator -> STM32 RX */
#endif

uint8_t seq = 0;
uint32_t next_us;

void setup()
{
    analogReadResolution(12);
    pinMode(ADC_PIN, INPUT);
#if OUT_UDP
    WiFi.mode(WIFI_STA);
    WiFi.begin(SSID, PASSWORD);
    WiFi.setSleep(false);                 /* no modem sleep: steady packet timing */
#endif
#if OUT_UART
    Serial2.begin(115200, SERIAL_8N1, -1, UART_TX);
#endif
    next_us = micros();
}

static void emit(int16_t v)
{
#if OUT_UART
    uint8_t lo = (uint8_t)v, hi = (uint8_t)((uint16_t)v >> 8);
    uint8_t f[6] = {0xA5, 0x5A, seq, lo, hi, (uint8_t)(seq ^ lo ^ hi)};
    Serial2.write(f, 6);
#endif
#if OUT_UDP
    if (npkt == 0) {                       /* "EMG1" + u32 packet seq + int16 samples (LE) */
        memcpy(pkt, "EMG1", 4);
        memcpy(pkt + 4, &pseq, 4);
    }
    memcpy(pkt + 8 + 2 * npkt, &v, 2);
    if (++npkt == PER_PACKET) {
        if (WiFi.status() == WL_CONNECTED) {
            udp.beginPacket(pc, PORT);
            udp.write(pkt, sizeof pkt);
            udp.endPacket();
        }
        npkt = 0;
        pseq++;
    }
#endif
    seq++;
}

void loop()
{
    while ((int32_t)(micros() - next_us) < 0) { }
    next_us += 1000000UL / FS;
    if ((int32_t)(micros() - next_us) > 20000) next_us = micros();   /* fell behind: resync */
    emit((int16_t)analogRead(ADC_PIN));    /* raw counts 0..4095; the STM32 high-passes them */
}
