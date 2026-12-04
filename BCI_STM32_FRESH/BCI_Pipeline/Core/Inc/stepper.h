/* 28BYJ-48 geared stepper through a ULN2003 board: four coil lines (IN1..IN4), half-stepping.
 * stepper_tick() runs from a 10 kHz timer interrupt; everything else from the main loop. */
#ifndef STEPPER_H
#define STEPPER_H
#include <stdint.h>

#define STEPPER_TICK_HZ 10000U

/* sps: half-steps per second at full speed (28BYJ-48 at 5 V: up to about 800-1000).
 * invert: swap the coil order, i.e. the turning direction. release_ms: de-energise the coils this
 * long after a move ends (the gearbox holds the shaft; 28BYJ-48 coils heat up if left on). */
void stepper_config(uint16_t sps, uint8_t invert, uint16_t release_ms);
void stepper_init(void);
void stepper_move(int32_t half_steps);    /* relative; + = clockwise (see stepper.c), adds to any move in progress */
int stepper_busy(void);
int32_t stepper_position(void);           /* half-steps from the start position */
int32_t stepper_target(void);
void stepper_stop(void);                  /* finish the half-step in progress, then hold */
void stepper_tick(void);
#endif
