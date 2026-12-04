#include "stepper.h"
#include "board.h"

/* Half-step coil patterns, bit0 = IN1 ... bit3 = IN4. Walking forward through the table turns a
 * 28BYJ-48 on a standard ULN2003 board clockwise seen from the shaft end; if yours turns the other
 * way (wiring varies), set invert. */
static const uint8_t seq[8] = {0x1, 0x3, 0x2, 0x6, 0x4, 0xC, 0x8, 0x9};

#define RAMP_STEPS 48          /* half-steps to reach full speed (and to slow down) */
#define START_SPS  250U        /* starting speed: below the 28BYJ-48 pull-in rate */

static volatile int32_t pos, target;
static volatile uint32_t wait_ticks, done_steps, idle_ticks;
static volatile uint8_t phase, energised;
static uint16_t full_sps = 700, release_ticks = 1000;
static uint8_t inv;

void stepper_config(uint16_t sps, uint8_t invert, uint16_t release_ms)
{
    if (sps < START_SPS) sps = START_SPS;
    if (sps > 1200) sps = 1200;
    full_sps = sps;
    inv = invert ? 1 : 0;
    release_ticks = (uint16_t)((uint32_t)release_ms * STEPPER_TICK_HZ / 1000U);
}

void stepper_init(void)
{
    pos = target = 0; wait_ticks = 0; done_steps = 0; idle_ticks = 0; phase = 0; energised = 0;
    board_coils(0);
}

void stepper_move(int32_t half_steps)
{
    board_irq_off();
    if (pos == target) done_steps = 0;          /* a fresh move starts its ramp from rest */
    target += half_steps;
    board_irq_on();
}

int stepper_busy(void) { return pos != target; }
int32_t stepper_position(void) { return pos; }
int32_t stepper_target(void) { return target; }

void stepper_stop(void)
{
    board_irq_off();
    target = pos;
    board_irq_on();
}

static uint32_t period_ticks(void)
{
    int32_t left = target - pos;
    if (left < 0) left = -left;
    uint32_t r = done_steps < (uint32_t)left ? done_steps : (uint32_t)left;   /* ramp up and down */
    uint32_t sps = r >= RAMP_STEPS ? full_sps : START_SPS + (full_sps - START_SPS) * r / RAMP_STEPS;
    return STEPPER_TICK_HZ / sps;
}

void stepper_tick(void)
{
    if (pos == target) {
        if (energised && release_ticks && ++idle_ticks >= release_ticks) {
            board_coils(0); energised = 0;
        }
        return;
    }
    idle_ticks = 0;
    if (wait_ticks) { wait_ticks--; return; }
    int dir = target > pos ? 1 : -1;
    phase = (uint8_t)((phase + (dir * (inv ? -1 : 1)) + 8) & 7);
    board_coils(seq[phase]);
    energised = 1;
    pos += dir;
    done_steps++;
    wait_ticks = period_ticks() - 1;
}
