"""Block diagram of the STM32 MI + ErrP pipeline -> SVG (vector, for the report / PPT).
Text widths are checked with Arial's real metrics so nothing overflows its box.

    python make_architecture.py                 # -> stm32_architecture.svg next to this file
PNG / PDF: render the SVG with headless Chrome (see STM32_PIPELINE_PLAN.md, "Diagram")."""
import sys
from pathlib import Path
from PIL import ImageFont

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("stm32_architecture.svg")
W, H = 1920, 1080
FONT = "Arial, Helvetica, sans-serif"
_fonts = {}
problems = []


def width(text, size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    return _fonts[key].getlength(text)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


parts = []


def text(x, y, s, size=14, bold=False, color="#1f2933", anchor="start", italic=False, maxw=None):
    if maxw is not None and width(s, size, bold) > maxw:
        problems.append(f"too wide ({width(s, size, bold):.0f} > {maxw:.0f}): {s}")
    extra = (' font-weight="bold"' if bold else "") + (' font-style="italic"' if italic else "")
    parts.append(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}"{extra}'
                 f' fill="{color}" text-anchor="{anchor}">{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke, rx=10, dash=None, sw=1.6):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{extra}/>')


def block(x, y, w, h, title, lines=(), fill="#ffffff", stroke="#9aa5b1", size=14, tsize=16,
          center=True, rx=8):
    """A box with a bold title and detail lines, vertically centred."""
    rect(x, y, w, h, fill, stroke, rx=rx)
    lh = size + 5
    total = tsize + 4 + lh * len(lines)
    y0 = y + (h - total) / 2 + tsize - 2
    cx = x + w / 2
    anc, tx = ("middle", cx) if center else ("start", x + 12)
    text(tx, y0, title, tsize, True, anchor=anc, maxw=w - 16)
    for i, ln in enumerate(lines):
        text(tx, y0 + 6 + lh * (i + 1), ln, size, anchor=anc, color="#334155", maxw=w - 16)


def line(pts, color="#2f3b4c", sw=2.0, dash=None, head=True, marker="arrow"):
    d = " ".join(f"{'M' if i == 0 else 'L'}{x},{y}" for i, (x, y) in enumerate(pts))
    extra = (f' stroke-dasharray="{dash}"' if dash else "") + (f' marker-end="url(#{marker})"' if head else "")
    parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"'
                 f'{extra}/>')


# ---------------- colours ----------------
SUBJ_F, SUBJ_S = "#fff5ea", "#df9a55"
HW_F, HW_S = "#f3f4f6", "#8d96a0"
PC_F, PC_S, PC_B = "#edf3fb", "#5a8bc6", "#9dbbe0"
ST_F, ST_S, ST_B = "#edf7ef", "#4e9a5e", "#97cba3"
ACT_F, ACT_S = "#f4effa", "#8e72b8"
ISO = "#d23c3c"
FB = "#6b7280"

parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
parts.append('<defs>'
             '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#2f3b4c"/></marker>'
             f'<marker id="arrowfb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
             f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{FB}"/></marker>'
             '</defs>')

# ---------------- title + legend ----------------
text(40, 58, "Hybrid EEG + EMG BCI: STM32 MI / ErrP pipeline", 30, True, "#111827")
text(40, 90, "The PC streams the EEG and shows the decisions; filtering, both classifiers, the EMG "
     "start / stop detector and the motor run on the STM32", 16, color="#4b5563")
lx, ly = 1440, 36
line([(lx, ly), (lx + 46, ly)])
text(lx + 56, ly + 5, "data and commands", 14)
line([(lx, ly + 24), (lx + 46, ly + 24)], color=FB, dash="7 5", marker="arrowfb")
text(lx + 56, ly + 29, "what the subject sees (feedback)", 14)
line([(lx, ly + 48), (lx + 46, ly + 48)], color=ISO, sw=2.4, dash="9 6", head=False)
text(lx + 56, ly + 53, "electrical isolation barrier", 14)

# ---------------- subject ----------------
rect(40, 120, 240, 760, SUBJ_F, SUBJ_S, rx=14)
text(160, 150, "Subject", 20, True, anchor="middle")
SX, SW_ = 58, 204
block(SX, 175, SW_, 130, "EEG cap", ["Ultracortex, 8 channels", "Fz FC5 FC6 C3", "Cz C4 P3 P4",
                                     "ref A1 · bias A2"], stroke=SUBJ_S)
block(SX, 330, SW_, 150, "Brain signals used", ["MI: imagined left or", "right hand (C3 / C4)",
                                                "ErrP: response to a", "wrong move (Fz / Cz)"],
      stroke=SUBJ_S)
block(SX, 535, SW_, 120, "Feedback seen", ["cursor on the screen", "motor pointer turning"],
      stroke=SUBJ_S)
block(SX, 715, SW_, 140, "Forearm EMG", ["wrist flexors, 1 channel", "1 clench = start",
                                         "2 clenches = stop"], stroke=SUBJ_S)

# ---------------- acquisition hardware ----------------
AX, AW = 330, 240
block(AX, 175, AW, 130, "OpenBCI Cyton", ["8 ch · 250 Hz · 24-bit", "battery powered"],
      fill=HW_F, stroke=HW_S)
line([(AX + AW / 2, 305), (AX + AW / 2, 362)])
text(AX + AW / 2 + 10, 340, "RF 2.4 GHz (wireless)", 13, color="#4b5563")
block(AX, 365, AW, 75, "USB dongle", ["BrainFlow serial"], fill=HW_F, stroke=HW_S)
block(AX, 715, AW, 140, "EMG digitiser", ["BioAmp EXG Pill + ESP32", "500 Hz, battery powered",
                                           "Wi-Fi via the PC, or UART"], fill=HW_F, stroke=HW_S)
line([(SX + SW_, 240), (AX, 240)])
line([(SX + SW_, 785), (AX, 785)])
# isolation barrier on the EMG path
parts.append(f'<line x1="598" y1="695" x2="598" y2="875" stroke="{ISO}" stroke-width="2.6" '
             f'stroke-dasharray="9 6"/>')
text(598, 895, "isolation", 13, True, ISO, anchor="middle")

# ---------------- PC ----------------
PX, PW = 620, 390
rect(PX, 120, PW, 600, PC_F, PC_S, rx=14)
text(PX + PW / 2, 150, "PC: biopipe GUI", 20, True, anchor="middle")
text(PX + PW / 2, 173, "EEG tab › Live › MI + ErrP on the STM32", 14, color="#334155", anchor="middle")
BX, BW = PX + 18, PW - 36
block(BX, 190, BW, 68, "Acquisition + stream clock", ["BrainFlow; PC time ↔ EEG sample index"],
      stroke=PC_B)
block(BX, 270, BW, 58, "Signal quality", ["railed / flat channels pause the loop"], stroke=PC_B)
block(BX, 340, BW, 68, "EEG forwarder", ["raw µV, model electrode order, 1 frame per sample"], stroke=PC_B)
block(BX, 420, BW, 68, "Event timing", ["feedback onset → EEG sample index"], stroke=PC_B)
block(BX, 500, BW, 68, "Settings, models, fallbacks", ["SPACE start / stop when no EMG; ← → key mode",
                                                       "veto, ErrP delay; models from the Train tab"], stroke=PC_B)
block(BX, 580, BW, 120, "Display + log", ["cursor and target boxes, motor position",
                                          "MI side, P(error), KEEP / VETO",
                                          "per-cycle CSV with MCU timing"], stroke=PC_B)
for y0, y1 in ((258, 270), (328, 340)):
    line([(BX + BW / 2, y0), (BX + BW / 2, y1)])
# dongle -> acquisition
line([(AX + AW, 402), (600, 402), (600, 224), (BX, 224)])

# ---------------- STM32 ----------------
TX, TW = 1190, 470
rect(TX, 120, TW, 760, ST_F, ST_S, rx=14)
text(TX + TW / 2, 150, "STM32: Cortex-M4F with FPU", 20, True, anchor="middle")
text(TX + TW / 2, 173, "NUCLEO-F446ZE  ·  STM32F407 Discovery", 14, color="#334155", anchor="middle")
IX, IW = TX + 18, TW - 36
HW2 = (IW - 12) / 2
LX, RX = IX, IX + HW2 + 12
block(IX, 190, IW, 62, "USB frame parser + EEG ring buffer", ["frame and sample-index checks, last 3 s"],
      stroke=ST_B)
block(LX, 272, HW2, 58, "MI band", ["8–30 Hz causal IIR (double)"], stroke=ST_B)
block(RX, 272, HW2, 58, "ErrP band", ["1–10 Hz causal IIR (double)"], stroke=ST_B)
block(LX, 350, HW2, 180, "MI decoder (float, FPU)", ["newest 2 s window", "covariance 8 × 8",
                                                     "tangent space (36)", "logistic regression",
                                                     "→ left / right, p"], stroke=ST_B)
block(RX, 350, HW2, 180, "ErrP decoder (float, FPU)", ["−0.2 … +0.8 s epoch", "xDAWN + prototypes",
                                                       "covariance 12 × 12", "tangent space (78)",
                                                       "logistic regression", "→ P(error)"], stroke=ST_B)
block(IX, 552, IW, 128, "Loop controller (state machine)",
      ["LOCKED → SETTLE → MI → MOVE → ErrP", "→ KEEP or VETO → HOLD → MI → …",
       "veto: P(error) ≥ threshold, motor steps back"], stroke=ST_B)
block(LX, 712, HW2, 146, "EMG clench detector", ["envelope, on / off thresholds",
                                                 "(calibrated in the GUI)",
                                                 "1 clench → START", "2 clenches → STOP"], stroke=ST_B)
block(RX, 712, HW2, 146, "Stepper control", ["10 kHz tick, half-steps, ramp", "left → clockwise",
                                             "right → anticlockwise", "veto → step back"], stroke=ST_B)
for cx in (LX + HW2 / 2, RX + HW2 / 2):
    line([(cx, 252), (cx, 272)])
    line([(cx, 330), (cx, 350)])
    line([(cx, 530), (cx, 552)])
line([(LX + HW2 / 2, 712), (LX + HW2 / 2, 680)])          # EMG detector -> controller
line([(RX + HW2 / 2, 680), (RX + HW2 / 2, 712)])          # controller -> stepper control

# ---------------- PC <-> STM32 over USB ----------------
GX = 1040
for y in (374, 454, 534):
    line([(BX + BW, y), (GX, y)], head=False)
line([(GX, 534), (GX, 221), (IX, 221)])
text(GX + 12, 370, "raw EEG samples", 13, color="#334155", maxw=135)
text(GX + 12, 450, "event sample index", 13, color="#334155", maxw=135)
text(GX + 12, 530, "settings, models", 13, color="#334155", maxw=135)
text(GX + 12, 194, "USB CDC", 13, True, "#334155", maxw=135)
text(GX + 12, 211, "(virtual COM port)", 13, color="#334155", maxw=135)
line([(IX, 640), (BX + BW, 640)])
for i, s in enumerate(("START / STOP, state", "MI side + p, MOVE")):
    text((BX + BW + IX) / 2, 604 + 17 * i, s, 13, color="#334155", anchor="middle", maxw=165)
for i, s in enumerate(("P(error), KEEP / VETO", "MCU timing")):
    text((BX + BW + IX) / 2, 662 + 17 * i, s, 13, color="#334155", anchor="middle", maxw=165)

# ---------------- EMG path straight to the STM32 ----------------
line([(AX + AW, 785), (LX, 785)])
text(800, 775, "EMG samples (isolated UART; or Wi-Fi via the PC)", 13, color="#334155", anchor="middle")

# ---------------- actuator ----------------
MX, MW = 1710, 170
block(MX, 575, MW, 92, "Motor supply", ["separate, not", "body-connected"], fill=ACT_F, stroke=ACT_S,
      size=13)
block(MX, 735, MW, 100, "ULN2003 driver", ["IN1–IN4 coil lines", "from 4 GPIO pins"], fill=ACT_F, stroke=ACT_S)
block(MX, 880, MW, 80, "28BYJ-48 stepper", ["5 V, + pointer"], fill=ACT_F, stroke=ACT_S)
line([(MX + MW / 2, 667), (MX + MW / 2, 735)])
line([(MX + MW / 2, 835), (MX + MW / 2, 880)])
line([(RX + HW2, 785), (MX, 785)])

# ---------------- feedback to the subject ----------------
line([(BX, 610), (SX + SW_, 610)], color=FB, dash="7 5", marker="arrowfb")
text(450, 600, "screen", 13, color=FB, anchor="middle")
line([(MX + MW / 2, 960), (MX + MW / 2, 1010), (22, 1010), (22, 625), (SX, 625)], color=FB,
     dash="7 5", marker="arrowfb")
text(900, 1002, "motor movement seen by the subject", 13, color=FB, anchor="middle")
# offline training note
text(PX + PW / 2, 745, "Training stays on the PC; only the trained parameters go to the STM32", 13,
     color="#4b5563", anchor="middle", italic=True)

svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
       + "\n".join(parts) + "\n</svg>\n")
OUT.write_text(svg, encoding="utf-8")
print("wrote", OUT, f"({len(svg)} bytes)")
print("\n".join(problems) or "all text fits")
