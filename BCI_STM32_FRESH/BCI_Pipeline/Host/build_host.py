"""Build the firmware's application code (Core/Src, minus board_stm32.c) + Host/host_board.c into a
shared library for the PC: the parity tests and biopipe's "virtual STM32" load it with ctypes.

    python Host/build_host.py            # both builds: float (the firmware default) and double
    python Host/build_host.py --f32      # float only

Output: build/bci_host_f32.dll (float decoders, as on the board) and build/bci_host_f64.dll (.so on Linux). Needs gcc on PATH
(MinGW-w64 on Windows, e.g. Strawberry Perl's C:\\Strawberry\\c\\bin).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXT = ".dll" if os.name == "nt" else ".so"


def find_gcc() -> str:
    for cand in (os.environ.get("CC"), "gcc", r"C:\Strawberry\c\bin\gcc.exe"):
        if cand and (shutil.which(cand) or Path(cand).exists()):
            return shutil.which(cand) or cand
    raise SystemExit("gcc not found: install MinGW-w64 (or Strawberry Perl) or set CC")


def sources() -> list:
    src = sorted(p for p in (ROOT / "Core" / "Src").glob("*.c") if p.name != "board_stm32.c")
    return [str(p) for p in src] + [str(ROOT / "Host" / "host_board.c")]


def build(precision: str, gcc: str, quiet=False) -> Path:
    out = ROOT / "build" / f"bci_host_{precision}{EXT}"
    out.parent.mkdir(exist_ok=True)
    cmd = [gcc, "-shared", "-O2", "-std=c11", "-Wall", "-Wextra", "-Wno-unused-parameter",
           "-I", str(ROOT / "Core" / "Inc"), "-o", str(out), *sources(), "-lm"]
    if precision == "f64":
        cmd.insert(1, "-DBCI_MATH_F64")
    if os.name != "nt":
        cmd.insert(1, "-fPIC")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"build {precision} failed")
    if r.stderr.strip() and not quiet:
        sys.stderr.write(r.stderr)
    return out


def ensure(precision="f32") -> Path:
    """Path to the host library, rebuilt when any C source / header is newer."""
    out = ROOT / "build" / f"bci_host_{precision}{EXT}"
    newest = max(p.stat().st_mtime for p in [*ROOT.glob("Core/**/*.[ch]"), *ROOT.glob("Host/*.c")]
                 if p.name != "board_stm32.c")
    if not out.exists() or out.stat().st_mtime < newest:
        build(precision, find_gcc(), quiet=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--f32", action="store_true")
    ap.add_argument("--f64", action="store_true")
    a = ap.parse_args()
    which = [p for p, on in (("f64", a.f64), ("f32", a.f32)) if on] or ["f64", "f32"]
    gcc = find_gcc()
    for p in which:
        print("built", build(p, gcc))
