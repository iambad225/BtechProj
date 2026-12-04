#ifndef EEG_PROTOCOL_H
#define EEG_PROTOCOL_H
/* All 4-byte ASCII command headers, then little-endian fixed-size payload.
 * EEG0: uint32 index + 8 float32 in microvolts (36 bytes); no reply.
 * STAT: no payload, ASCII status barrier after batches <= 32 samples.
 * RST0: no payload, reset stream and gate; reply OK:RESET.
 * EVNT: uint32 event index; reply PRED,PPM,DIR,STATE,MS.
 * ERPP: 78 float32; legacy feature-only inference; no actuator action.
 * FILT: uint32 index + uint8 filter (0 ErrP,1 MI); binary FLTR + 8 floats.
 * FTRS: binary FEAT + 78 float32 (last valid embedded ErrP).
 * MIPR: diagnostic MI on latest 500 samples; never moves.
 * MIRN: one MI decode on the exact Go-indexed 500-sample window.
 * GO00: uint32 estimated Go cue sample index, reply STAT.
 * VER0: protocol version + compiled PWM flag.
 * MIFR: binary MIFT + 54 float32 (last valid MI).
 * MID0: deployed MI model ID (SHA-256 prefix) or UNTRAINED.
 * GATE: uint8 valid, uint8 clench; reply status.
 * Request replies serially; do not pipeline requests other than EEG0.
 */
#define EEG_RX_CAP 4096U
#endif
