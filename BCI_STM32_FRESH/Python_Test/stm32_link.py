"""Native USB CDC protocol for supplied STM32 errp_cdc.c firmware.
STM32 CDC enumerates on a NEW Windows COM port (not ST-LINK COM8).
"""
import numpy as np
import serial

class STM32Link:
    def __init__(self, port):
        self.port = port
        self.ser = None
    def open(self):
        self.ser = serial.Serial(self.port, 115200, timeout=2.5, write_timeout=2.5)
        self.ser.reset_input_buffer()
        return self
    def predict(self, features):
        values = np.asarray(features, dtype='<f4').reshape(-1)
        if len(values) != 78 or not np.all(np.isfinite(values)):
            raise ValueError('Need 78 finite EEG features')
        self.ser.write(b'ERPP' + values.tobytes())
        for _ in range(4):
            line = self.ser.readline().decode('ascii', errors='replace').strip()
            if line.startswith('PRED:'):
                fields = dict(kv.split(':',1) for kv in line.split(','))
                label = int(fields['PRED'])
                p = int(fields['PPM'])/1_000_000
                if label not in (0,1) or not (0 <= p <= 1):
                    raise ValueError(f'Invalid STM32 result {line!r}')
                return label, p
            if line.startswith('ERR:'):
                raise RuntimeError(f'STM32 says {line}')
        raise TimeoutError(f'No STM32 reply on {self.port}; check CDC cable and firmware')
    def close(self):
        if self.ser is not None:
            self.ser.close()
            self.ser = None
