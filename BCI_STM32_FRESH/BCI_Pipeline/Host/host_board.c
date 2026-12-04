/* board.h for the PC: the firmware's application code compiled as a DLL / shared library. Used by
 * the parity tests and by biopipe's "virtual STM32" (core/stm32_link.py, HostTransport): the same
 * C code that runs on the board, fed the same bytes. */
#include "board.h"
#include "bci_app.h"
#include "stepper.h"
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#define EXPORT __declspec(dllexport)
#else
#include <time.h>
#define EXPORT __attribute__((visibility("default")))
#endif

static uint32_t sim_ms;
static int real_clock;
static uint8_t out[1 << 17];
static uint32_t out_n, out_lost;
static uint8_t coils;
static uint32_t coil_writes;
static uint32_t rng = 0x12345678U;

static uint64_t counter(void)
{
#ifdef _WIN32
    LARGE_INTEGER c; QueryPerformanceCounter(&c); return (uint64_t)c.QuadPart;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
#endif
}

static uint64_t counter_hz(void)
{
#ifdef _WIN32
    LARGE_INTEGER f; QueryPerformanceFrequency(&f); return (uint64_t)f.QuadPart;
#else
    return 1000000000ULL;
#endif
}

const char *board_name(void) { return "HOST"; }
uint32_t board_millis(void) { return real_clock ? (uint32_t)(counter() * 1000ULL / counter_hz()) : sim_ms; }
uint32_t board_cycles(void) { return (uint32_t)counter(); }
uint32_t board_cycles_per_us(void) { uint64_t c = counter_hz() / 1000000ULL; return c ? (uint32_t)c : 1; }
void board_start(void) {}
void board_coils(uint8_t p) { coils = p; coil_writes++; }
void board_led(int on) { (void)on; }
int board_usb_ready(void) { return 1; }
int board_usb_send(const uint8_t *buf, uint16_t n)
{
    if (out_n + n > sizeof out) { out_lost += n; return 0; }
    memcpy(out + out_n, buf, n); out_n += n;
    return 0;
}
uint32_t board_random(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
void board_irq_off(void) {}
void board_irq_on(void) {}

/* ---- exported to Python (ctypes) ---- */
EXPORT void host_init(void) { out_n = out_lost = 0; coil_writes = 0; bci_app_init(); }
EXPORT void host_feed(const uint8_t *buf, uint32_t n) { bci_app_usb_rx(buf, n); }
EXPORT void host_poll(void) { bci_app_poll(); }
EXPORT void host_tick(uint32_t n) { while (n--) bci_app_tick(); }
EXPORT void host_emg_bytes(const uint8_t *buf, uint32_t n) { while (n--) bci_app_emg_byte(*buf++); }
EXPORT void host_set_ms(uint32_t ms) { sim_ms = ms; }
EXPORT void host_real_clock(int on) { real_clock = on; }
EXPORT void host_seed(uint32_t s) { rng = s ? s : 1; }
EXPORT uint32_t host_read(uint8_t *buf, uint32_t cap)
{
    uint32_t n = out_n < cap ? out_n : cap;
    memcpy(buf, out, n);
    memmove(out, out + n, out_n - n);
    out_n -= n;
    return n;
}
EXPORT uint32_t host_lost(void) { return out_lost; }
EXPORT uint32_t host_coils(void) { return coils; }
EXPORT uint32_t host_coil_writes(void) { return coil_writes; }
EXPORT int32_t host_motor_pos(void) { return stepper_position(); }
