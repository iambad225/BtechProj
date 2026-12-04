"""PC side of the STM32 MI + ErrP pipeline (firmware BCI_STM32_FRESH/BCI_Pipeline, "PIPE1").

PC -> MCU: binary frames, a 4-byte ASCII tag + fixed-size little-endian payload (sizes in TAGS).
MCU -> PC: ASCII lines ``TAG:k=v,k=v`` (integers only; probabilities in parts per million, raw
floats as 8 hex digits) - see the firmware README for the full list.

Transports:
* ``SerialTransport`` - the real board over USB CDC (needs pyserial).
* ``HostTransport``  - the *same firmware C code* compiled for the PC (Host/build_host.py), loaded
  with ctypes: a "virtual STM32" for the GUI without hardware, and the parity tests.

``EMGForwarder`` passes the Wi-Fi EMG digitiser's samples (EMG_Digitiser.ino, OUT_UDP) to the board,
whose clench detector then runs on them as on its own UART input.
"""
from __future__ import annotations

import ctypes
import queue
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

FW_ROOT = Path(__file__).resolve().parents[2] / "BCI_STM32_FRESH" / "BCI_Pipeline"
FS = 250
N_CH = 8

TAGS = {"EEG0": 36, "STAT": 0, "RST0": 0, "VER0": 0, "MID0": 0, "CFG0": 44, "RUN0": 1, "EVNT": 8,
        "MANU": 1, "MODB": 21, "MODC": 68, "MODE": 4, "EMGI": 4, "TERR": 4, "TMI0": 4, "TFLT": 5,
        "TFEA": 1}
KIND_MI, KIND_ERRP = 1, 2
MANUAL_LEFT, MANUAL_RIGHT = 1, 2
CFG_VERSION = 1
CFG_FMT = "<BBBBHHHHHHHBBffffHHHH"
assert struct.calcsize(CFG_FMT) == TAGS["CFG0"]
CFG_FIELDS = ("version", "manual", "invert", "flip_pct", "settle_ms", "mi_ms", "hold_ms",
              "event_timeout_ms", "step_deg_x10", "stepper_sps", "steps_per_rev", "emg_enable",
              "emg_stream", "veto", "mi_min_p", "emg_on", "emg_off", "emg_min_on_ms",
              "emg_double_ms", "emg_fs", "emg_stale_ms")
DEFAULT_CFG = dict(version=CFG_VERSION, manual=0, invert=0, flip_pct=30, settle_ms=2000,
                   mi_ms=3000, hold_ms=1500, event_timeout_ms=1500, step_deg_x10=300,
                   stepper_sps=700, steps_per_rev=4096, emg_enable=0, emg_stream=0, veto=0.5,
                   mi_min_p=0.0, emg_on=50.0, emg_off=25.0, emg_min_on_ms=80, emg_double_ms=600,
                   emg_fs=500, emg_stale_ms=300)
# lines that are not replies to a request: the loop's own reports
EVENT_TAGS = {"START", "STOP", "STATE", "MI", "MOVE", "ERRP", "CLENCH", "EMG"}


class LinkError(RuntimeError):
    pass


# ---------------- frames (PC -> MCU) ----------------
def frame(tag: str, payload: bytes = b"") -> bytes:
    if TAGS.get(tag) != len(payload):
        raise ValueError(f"{tag}: payload {len(payload)} bytes, expected {TAGS.get(tag)}")
    return tag.encode("ascii") + payload


_EEG_DT = np.dtype([("tag", "S4"), ("idx", "<u4"), ("x", "<f4", (N_CH,))])


def eeg_frames(start: int, block: np.ndarray) -> bytes:
    """EEG0 frames for consecutive samples start, start+1, ... (block: n x 8, raw µV)."""
    block = np.asarray(block, dtype=np.float64)
    if block.ndim != 2 or block.shape[1] != N_CH:
        raise ValueError(f"expected n x {N_CH} samples, got {block.shape}")
    a = np.empty(block.shape[0], dtype=_EEG_DT)
    a["tag"] = b"EEG0"
    a["idx"] = np.arange(start, start + block.shape[0], dtype=np.uint64).astype("<u4")
    a["x"] = block.astype("<f4")
    return a.tobytes()


def cfg_payload(cfg: dict) -> bytes:
    c = {**DEFAULT_CFG, **cfg}
    return struct.pack(CFG_FMT, *[c[k] for k in CFG_FIELDS])


def model_frames(kind: int, blob: bytes, model_id: str) -> list:
    """MODB (kind, size, 16-char ID), MODC 64-byte chunks in order, MODE (CRC-32)."""
    import zlib
    mid = model_id.encode("ascii", "replace")[:16].ljust(16, b"\0")
    out = [frame("MODB", struct.pack("<BI", kind, len(blob)) + mid)]
    for off in range(0, len(blob), 64):
        out.append(frame("MODC", struct.pack("<I", off) + blob[off:off + 64].ljust(64, b"\0")))
    out.append(frame("MODE", struct.pack("<I", zlib.crc32(blob) & 0xFFFFFFFF)))
    return out


# ---------------- lines (MCU -> PC) ----------------
def parse_line(line: str):
    """'MI:seq=3,side=L,pl=812000' -> ('MI', {'seq': '3', 'side': 'L', 'pl': '812000'}).
    Bare words (``CFG:ok,...``) become key -> ''. """
    tag, _, rest = line.strip().partition(":")
    d = {}
    for part in rest.split(",") if rest else []:
        k, eq, v = part.partition("=")
        d[k.strip()] = v.strip() if eq else ""
    return tag, d


def hexf(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def ppm(v) -> float:
    return int(v) / 1e6


# ---------------- transports ----------------
class SerialTransport:
    """The board's USB CDC virtual COM port. Needs pyserial (``pip install pyserial``)."""

    def __init__(self, port: str):
        try:
            import serial
        except ImportError as e:
            raise LinkError("pyserial is not installed: pip install pyserial") from e
        self.name = port
        self.ser = serial.Serial(port, 115200, timeout=0.02, write_timeout=1.0)
        self.ser.reset_input_buffer()

    def write(self, b: bytes):
        self.ser.write(b)

    def read(self) -> bytes:
        n = self.ser.in_waiting
        return self.ser.read(n if n else 1)

    def service(self):
        pass

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    @staticmethod
    def ports() -> list:
        try:
            from serial.tools import list_ports
        except ImportError:
            return []
        return [(p.device, p.description or "") for p in list_ports.comports()]


class HostTransport:
    """The firmware's application code as a PC library. ``real_clock``: the MCU's millisecond clock
    follows the PC's (GUI); otherwise the caller drives it with set_ms() (tests). A library file can
    be loaded once per process, so use one HostTransport per precision at a time."""
    _loaded = {}

    def __init__(self, precision: str = "f32", real_clock: bool = True, seed: int = 0):
        sys.path.insert(0, str(FW_ROOT / "Host"))
        try:
            import build_host
        finally:
            sys.path.pop(0)
        path = build_host.ensure(precision) if precision not in self._loaded else None
        lib = self._loaded.get(precision) or ctypes.CDLL(str(path))
        self._loaded[precision] = lib
        lib.host_read.restype = ctypes.c_uint32
        lib.host_read.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.host_feed.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.host_emg_bytes.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
        lib.host_tick.argtypes = [ctypes.c_uint32]
        lib.host_set_ms.argtypes = [ctypes.c_uint32]
        lib.host_motor_pos.restype = ctypes.c_int32
        for f in ("host_coils", "host_coil_writes", "host_lost"):
            getattr(lib, f).restype = ctypes.c_uint32
        self.lib, self.name = lib, f"virtual STM32 ({precision})"
        self.precision, self.real_clock = precision, real_clock
        self._lock = threading.Lock()
        self._buf = ctypes.create_string_buffer(1 << 16)
        with self._lock:
            lib.host_real_clock(1 if real_clock else 0)
            lib.host_set_ms(0)
            lib.host_seed(seed or 0x2545F491)
            lib.host_init()
        self._t_tick = time.perf_counter()

    def write(self, b: bytes):
        """Feed and let the firmware parse it straight away (its RX FIFO holds 4 kB, its parser
        takes 2 kB per poll)."""
        with self._lock:
            for i in range(0, len(b), 1024):
                self.lib.host_feed(b[i:i + 1024], len(b[i:i + 1024]))
                self.lib.host_poll()

    def read(self) -> bytes:
        with self._lock:
            n = self.lib.host_read(self._buf, len(self._buf))
            return self._buf.raw[:n]

    def service(self):
        """Main-loop poll + the 10 kHz stepper ticks due since the last call (real clock)."""
        with self._lock:
            if self.real_clock:
                now = time.perf_counter()
                n = int((now - self._t_tick) * 10000)
                if n > 0:
                    self._t_tick += n / 10000.0
                    self.lib.host_tick(min(n, 20000))
            self.lib.host_poll()

    # simulated time (tests)
    def set_ms(self, ms: int):
        with self._lock:
            self.lib.host_set_ms(int(ms) & 0xFFFFFFFF)

    def tick(self, n: int):
        with self._lock:
            self.lib.host_tick(int(n))

    def emg_bytes(self, b: bytes):
        with self._lock:
            self.lib.host_emg_bytes(b, len(b))

    def motor(self):
        with self._lock:
            return int(self.lib.host_motor_pos()), int(self.lib.host_coils())

    def close(self):
        pass


def emg_uart_frames(samples, seq0: int = 0) -> bytes:
    """What the isolated EMG digitiser sends: A5 5A seq lo hi chk per int16 sample."""
    out = bytearray()
    for i, v in enumerate(np.clip(np.round(samples), -32768, 32767).astype(np.int16)):
        s = (seq0 + i) & 0xFF
        lo, hi = int(v) & 0xFF, (int(v) >> 8) & 0xFF
        out += bytes((0xA5, 0x5A, s, lo, hi, s ^ lo ^ hi))
    return bytes(out)


# ---------------- link ----------------
class STM32Link:
    """Request / reply plus the loop's asynchronous reports.

    ``start()`` runs a reader thread (GUI); without it, call ``pump()`` to process what the MCU
    sent (tests). Loop reports and errors arrive on ``events`` as (tag, dict, pc_time)."""

    def __init__(self, transport):
        self.t = transport
        self.events: "queue.Queue" = queue.Queue()
        self._partial = b""
        self._cv = threading.Condition()
        self._replies = []                 # (tag, dict, raw line) not yet claimed
        self._wlock = threading.Lock()
        self._thread = None
        self._running = False
        self.lines_seen = 0
        self.log = []                      # last raw lines, for the GUI

    # ----- reading -----
    def pump(self) -> int:
        self.t.service()
        data = self.t.read()
        if not data:
            return 0
        data = self._partial + data
        *lines, self._partial = data.split(b"\n")
        now = time.perf_counter()
        for raw in lines:
            line = raw.decode("ascii", "replace").strip()
            if line:
                self._dispatch(line, now)
        return len(lines)

    def _dispatch(self, line, now):
        self.lines_seen += 1
        self.log.append(line)
        if len(self.log) > 400:
            del self.log[:200]
        tag, d = parse_line(line)
        if tag in EVENT_TAGS:
            self.events.put((tag, d, now))
            return
        with self._cv:
            self._replies.append((tag, d, line))
            if len(self._replies) > 200:
                del self._replies[:100]
            self._cv.notify_all()
        if tag == "ERR":                  # errors also go to the event stream (GUI log)
            self.events.put((tag, d, now))

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._running:
            try:
                if not self.pump():
                    time.sleep(0.001)
            except Exception as e:                    # port unplugged etc.
                self.events.put(("LINK", {"error": str(e)}, time.perf_counter()))
                self._running = False

    def close(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        self.t.close()

    # ----- writing -----
    def send(self, b: bytes):
        with self._wlock:
            self.t.write(b)

    def request(self, b: bytes, tags, timeout=1.0):
        """Send and wait for the first reply line whose tag is in ``tags`` (or an ERR)."""
        tags = {tags} if isinstance(tags, str) else set(tags)
        with self._cv:
            self._replies.clear()
        self.send(b)
        end = time.perf_counter() + timeout
        while True:
            if not self._running:
                self.pump()
            with self._cv:
                for i, (tag, d, line) in enumerate(self._replies):
                    if tag in tags or tag == "ERR":
                        del self._replies[i]
                        if tag == "ERR":
                            raise LinkError(line)
                        return tag, d
                left = end - time.perf_counter()
                if left <= 0:
                    raise LinkError(f"no reply ({'/'.join(sorted(tags))})")
                if self._running:
                    self._cv.wait(min(left, 0.05))
            if not self._running:
                time.sleep(0.001)

    # ----- commands -----
    def version(self) -> dict:
        return self.request(frame("VER0"), "VER")[1]

    def model_ids(self) -> dict:
        return self.request(frame("MID0"), "MID")[1]

    def status(self) -> dict:
        return self.request(frame("STAT"), "STAT")[1]

    def reset(self):
        self.request(frame("RST0"), "OK")

    def configure(self, cfg: dict) -> dict:
        return self.request(frame("CFG0", cfg_payload(cfg)), "CFG")[1]

    def upload_model(self, kind: int, blob: bytes, model_id: str) -> dict:
        frames = model_frames(kind, blob, model_id)
        for i, fr in enumerate(frames[:-1]):
            self.send(fr)
            if i % 16 == 15:
                time.sleep(0.002)                     # let a real board keep up
        return self.request(frames[-1], "MOD", timeout=3.0)[1]

    def run(self, on: bool):
        self.send(frame("RUN0", bytes([1 if on else 0])))

    def event(self, seq: int, index: int):
        self.send(frame("EVNT", struct.pack("<II", seq & 0xFFFFFFFF, max(0, int(index)))))

    def manual(self, direction: int):
        self.send(frame("MANU", bytes([direction])))

    def send_eeg(self, start: int, block):
        self.send(eeg_frames(start, block))

    def inject_emg(self, samples):
        """EMG samples sent over USB (EMGI) instead of the isolated UART digitiser."""
        self.send(b"".join(frame("EMGI", struct.pack("<f", float(v))) for v in samples))

    # test commands (parity checks)
    def test_errp(self, index: int, timeout=1.0) -> dict:
        return self.request(frame("TERR", struct.pack("<I", index)), "TERR", timeout)[1]

    def test_mi(self, end: int, timeout=1.0) -> dict:
        return self.request(frame("TMI0", struct.pack("<I", end)), "TMI", timeout)[1]

    def filtered(self, index: int, band: int) -> np.ndarray:
        d = self.request(frame("TFLT", struct.pack("<IB", index, band)), "FLT")[1]
        return np.array([hexf(h) for h in d["v"].split()])

    def features(self, band: int) -> np.ndarray:
        d = self.request(frame("TFEA", bytes([band])), "FEA")[1]
        return np.array([hexf(h) for h in d["v"].split()]) if d.get("v") else np.zeros(0)


EMG_UDP_PORT = 4211


class EMGForwarder:
    """UDP packets from the Wi-Fi EMG digitiser ("EMG1" + u32 packet seq + int16 LE samples) ->
    the board's clench detector (EMGI frames). Wireless, so the body side stays isolated."""

    def __init__(self, link: STM32Link, port: int = EMG_UDP_PORT):
        self.link = link
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", port))
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self.packets = self.lost = 0
        self._last = None
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._running:
            try:
                data, _ = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if data[:4] != b"EMG1" or len(data) < 10 or (len(data) - 8) % 2:
                continue
            seq = struct.unpack_from("<I", data, 4)[0]
            if self._last is not None and seq != (self._last + 1) & 0xFFFFFFFF:
                self.lost += (seq - self._last - 1) & 0xFFFFFFFF
            self._last = seq
            try:
                self.link.inject_emg(np.frombuffer(data, dtype="<i2", offset=8))
            except Exception:
                pass
            self.packets += 1

    def close(self):
        self._running = False
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)
