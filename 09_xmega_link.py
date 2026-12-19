"""Lesson 9: Hardware-in-the-Loop link to ATxmega256A3BU Xplained over native USB CDC.

Goal: connect Python directly to the real physical board at 20 Hz (dt = 50 ms):
  - Send PWM command u in [0, 255] to onboard LCD backlight (PE4 / TCE1)
  - Read 6 real 12-bit ADC channels:
      [PA0 light sensor, PA1 NTC thermistor, PA2 RC filter, PA4, PA5, PA6 noise]
  - Run a step-response check (PWM 0 vs 255) to verify physical optical coupling.
"""

import time
import numpy as np
import serial
from serial.tools import list_ports

XMEGA_VID = 0x03EB
XMEGA_PID = 0x2404


def find_xmega_port() -> str:
    """Auto-detect the ATxmega256A3BU USB CDC virtual COM port."""
    for p in list_ports.comports():
        if p.vid == XMEGA_VID and p.pid == XMEGA_PID:
            return p.device
    raise RuntimeError("ATxmega256A3BU USB CDC port (03EB:2404) not found.")


class XmegaPlant:
    """Real physical plant wrapper around the ATxmega256A3BU USB CDC protocol."""

    def __init__(self, port: str | None = None, dt: float = 0.05) -> None:
        self.port = port or find_xmega_port()
        self.dt = dt
        self.ser = serial.Serial(self.port, 115200, timeout=0.5)
        time.sleep(0.15)
        self.ser.reset_input_buffer()

    def _query(self, cmd: str) -> tuple[int, np.ndarray]:
        self.ser.write(f"{cmd}\n".encode("ascii"))
        line = self.ser.readline().decode("ascii", errors="replace").strip()
        if not line.startswith("Y "):
            raise RuntimeError(f"Unexpected reply from MCU: {line!r}")
        parts = [int(v) for v in line[2:].split(",")]
        return parts[0], np.array(parts[1:], dtype=np.float32)

    def read(self) -> np.ndarray:
        """Read 6 raw 12-bit ADC channels without changing PWM."""
        _, adc = self._query("R")
        return adc

    def step(self, pwm: int) -> np.ndarray:
        """Apply PWM [0..255], wait dt seconds for physical response, then read ADC."""
        pwm_clipped = int(np.clip(round(pwm), 0, 255))
        self._query(f"U {pwm_clipped}")
        time.sleep(self.dt)
        return self.read()

    def close(self) -> None:
        try:
            self._query("U 0")
        except Exception:
            pass
        self.ser.close()


if __name__ == "__main__":
    plant = XmegaPlant(dt=0.05)
    print(f"Connected to ATxmega256A3BU on {plant.port} (20 Hz HIL link)")
    print("Running LCD backlight step test: PWM = 0 -> 255 -> 0...\n")
    print(" step | PWM | PA0 light | PA1 NTC | PA2 RC | PA4..PA6 (real noise)")

    try:
        seq = [0] * 10 + [255] * 15 + [0] * 10
        lights_off, lights_on = [], []
        for i, pwm in enumerate(seq):
            adc = plant.step(pwm)
            if 2 <= i < 10:
                lights_off.append(adc[0])
            elif 12 <= i < 25:
                lights_on.append(adc[0])
            if i % 3 == 0:
                print(
                    f"  {i:02d}  | {pwm:3d} |   {adc[0]:6.1f}  |  {adc[1]:6.1f} |"
                    f" {adc[2]:6.1f} | {adc[3]:5.0f}, {adc[4]:5.0f}, {adc[5]:5.0f}"
                )

        off_m, on_m = float(np.mean(lights_off)), float(np.mean(lights_on))
        print(f"\nOptical coupling check -> PA0(PWM=0): {off_m:.1f} | PA0(PWM=255): {on_m:.1f} | delta = {on_m - off_m:+.1f}")
        if on_m - off_m < 40:
            print("Tip: tilt a small white card/paper over LCD + LIGHT SENSOR to boost reflection!")
    finally:
        plant.close()
