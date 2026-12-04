"""Install the PIPE1 firmware (Core/Inc, Core/Src) into a CubeIDE project generated as README.md
describes (NUCLEO-F446ZE or STM32F407 Discovery), and add the five hooks inside USER CODE blocks so
CubeMX regeneration keeps them.

    python install.py --project "C:/.../MyCubeProject" --check     # report only
    python install.py --project "C:/.../MyCubeProject"             # copy + hooks (backup first)

Replaced or edited files are backed up next to the project first. Nothing outside USER CODE
blocks is edited; anything the script cannot do safely is reported for you to do by hand.
"""
from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def block(text, name):
    """(start, end) of the inside of /* USER CODE BEGIN name */ ... /* USER CODE END name */."""
    m = re.search(r"/\*\s*USER CODE BEGIN %s\s*\*/(.*?)/\*\s*USER CODE END %s\s*\*/"
                  % (re.escape(name), re.escape(name)), text, re.S)
    return (m.start(1), m.end(1)) if m else None


def add_to_block(text, name, line, nl, indent):
    b = block(text, name)
    if b is None:
        return text, f"no USER CODE {name} block"
    if line.strip() in text[b[0]:b[1]]:
        return text, None
    return text[:b[0]] + nl + indent + line + text[b[0]:], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    root = a.project.resolve()
    main_c, main_h = root / "Core/Src/main.c", root / "Core/Inc/main.h"
    cdc = root / "USB_DEVICE/App/usbd_cdc_if.c"
    for f in (main_c, main_h, cdc):
        if not f.is_file():
            raise SystemExit(f"Not a CubeIDE project with USB CDC: missing {f}")
    raw = {f: f.read_bytes() for f in (main_c, cdc)}
    nl = {f: "\r\n" if b"\r\n" in raw[f] else "\n" for f in raw}
    s, u, h = raw[main_c].decode(), raw[cdc].decode(), main_h.read_text()   # keep CRLF as is
    problems, notes = [], []

    # ---- what CubeMX must have generated ----
    ioc = "".join(f.read_text(errors="ignore") for f in root.glob("*.ioc"))
    lds = " ".join(f.name for f in root.glob("*.ld"))
    chip = "F407" if "STM32F407" in ioc + lds else "F446" if "STM32F446" in ioc + lds else "?"
    if chip == "?":
        notes.append("board not recognised (expected an STM32F446 or STM32F407 project)")
    if "MX_USB_DEVICE_Init" not in s:
        problems.append("USB_OTG_FS device + USB_DEVICE CDC middleware not enabled")
    if "htim6" not in s:
        problems.append("TIM6 not enabled (10 kHz stepper tick: PSC 83, ARR 99 at 84 MHz APB1 timer clock, "
                        "NVIC TIM6_DAC interrupt on)")
    uart = "huart2" if chip == "F407" else "huart6"
    if uart not in s:
        notes.append(f"{uart} (EMG digitiser) not enabled: set BCI_HAS_EMG_UART 0 in board_config.h, "
                     "or enable it (115200 8N1, global interrupt on)")
    if "STEP_IN1_Pin" not in h:
        notes.append("no GPIO labelled STEP_IN1..STEP_IN4: the motor stays off (label the four ULN2003 "
                     "outputs in CubeMX)")
    for cb in ("HAL_TIM_PeriodElapsedCallback", "HAL_UART_RxCpltCallback", "HAL_UART_ErrorCallback"):
        if re.search(r"(?m)^void\s+%s\s*\(" % cb, s):
            problems.append(f"main.c already defines {cb} (e.g. a TIM time base): set "
                            "BCI_OWN_HAL_CALLBACKS 1 in board_config.h and call board_on_timer() / "
                            "board_on_uart_rx() / board_on_uart_error() from it")
    ld = sorted(root.glob("*_FLASH.ld"))
    if ld:
        m = re.search(r"_Min_Stack_Size\s*=\s*(0x[0-9a-fA-F]+|\d+)", ld[0].read_text())
        if m and int(m.group(1), 0) < 0x2000:
            notes.append(f"{ld[0].name}: _Min_Stack_Size = {m.group(1)}; set 0x2000 (the decoders keep "
                         "their matrices on the stack)")

    # ---- hooks (inside USER CODE blocks only) ----
    s2, u2, errs = s, u, []
    for name, line, ind in (("Includes", '#include "bci_app.h"', ""), ("2", "bci_app_init();", "  "),
                            ("3", "bci_app_poll();", "    ")):
        s2, e = add_to_block(s2, name, line, nl[main_c], ind)
        if e:
            errs.append(f"main.c: {e} for {line}")
    u2, e = add_to_block(u2, "INCLUDE", '#include "bci_app.h"', nl[cdc], "")
    if e:
        errs.append(f"usbd_cdc_if.c: {e}")
    m = re.search(r"static\s+int8_t\s+CDC_Receive_FS\s*\([^;{}]*\)\s*\{(.*?)\n\}", u2, re.S)
    if not m:
        errs.append("usbd_cdc_if.c: CDC_Receive_FS not found")
    else:
        body = m.group(1)
        b6 = block(body, "6")
        if b6 is None or "USBD_CDC_ReceivePacket" not in body[b6[0]:b6[1]]:
            errs.append("usbd_cdc_if.c: CDC_Receive_FS's re-arm (SetRxBuffer / ReceivePacket / return) "
                        "must sit inside USER CODE 6 - move /* USER CODE END 6 */ below the return")
        elif "bci_app_usb_rx" not in body:
            body2 = body[:b6[0]] + f"{nl[cdc]}  bci_app_usb_rx(Buf, *Len);   /* before the re-arm */" + body[b6[0]:]
            u2 = u2[:m.start(1)] + body2 + u2[m.end(1):]
        if re.search(r"errp_cdc_feed\s*\(", body):
            problems.append("CDC_Receive_FS still feeds TRIAL3 (errp_cdc_feed): use a fresh project or "
                            "remove the TRIAL3 hooks first")
    if "errp_cdc_poll" in s or "bci_controller" in s:
        problems.append("main.c still calls TRIAL3 code: use a fresh project for PIPE1")

    files = sorted((HERE / "Core/Inc").glob("*.h")) + sorted((HERE / "Core/Src").glob("*.c"))
    print(f"Project {root}  ({chip})")
    for f in files:
        print("   ", f.relative_to(HERE))
    for n in notes:
        print("  note:", n)
    for p in problems + errs:
        print("  PROBLEM:", p)
    if a.check or problems or errs:
        print("Check only: nothing changed." if a.check else "Not installed: fix the problems above.")
        raise SystemExit(1 if problems or errs else 0)

    bak = root.parent / f"{root.name}_PIPE1_backup_{datetime.now():%Y%m%d_%H%M%S}"
    for f in [main_c, cdc] + [root / f.relative_to(HERE) for f in files]:
        if f.is_file():
            d = bak / f.relative_to(root); d.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, d)
    for f in files:
        shutil.copy2(f, root / f.relative_to(HERE))
    if s2 != s:
        main_c.write_bytes(s2.encode())
    if u2 != u:
        cdc.write_bytes(u2.encode())
    print("Installed; backup in", bak)
    print("CubeIDE: refresh (F5), Project > Clean, Build. Regenerating CubeMX keeps the hooks.")


if __name__ == "__main__":
    main()
