"""Per-wearer calibration: the analysis, the rest gate and the card on the Armband page (headless).

    python -m unittest tests.test_calibration -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from emg_arm.arm.driver import load_config  # noqa: E402
from emg_arm.armband import calibration  # noqa: E402
from emg_arm.armband.link import LinkState  # noqa: E402
from emg_arm.settings import Settings  # noqa: E402
from emg_arm.ui.main_window import MainWindow  # noqa: E402

APP = QApplication.instance() or QApplication([])
RNG = np.random.default_rng(1)


def signal(levels, samples=2000, roll=0.0):
    """Noise with the given RMS per EMG channel (a number means all eight), plus roll / pitch / yaw."""
    frames = np.zeros((samples, 11))
    frames[:, :8] = 2048 + RNG.standard_normal((samples, 8)) * np.broadcast_to(levels, 8)
    frames[:, 8] = roll
    return frames


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.cal = calibration.analyze(signal(5), signal([80] * 6 + [5, 5]))

    def test_reports_channels_that_did_not_respond(self):
        self.assertEqual(self.cal.weak_channels, (7, 8))

    def test_rejects_a_squeeze_that_is_no_stronger_than_rest(self):
        with self.assertRaises(calibration.CalibrationError):
            calibration.analyze(signal(5), signal(6))

    def test_rejects_too_little_data(self):
        with self.assertRaises(calibration.CalibrationError):
            calibration.analyze(signal(5, 100), signal(80, 100))

    def test_gate_is_quiet_at_rest_and_open_for_one_active_channel(self):
        gate = calibration.RestGate(self.cal)
        self.assertFalse(gate.is_resting(), "no data yet: leave it to the model")
        gate.push(signal(5, 100))
        self.assertTrue(gate.is_resting())
        gate.push(signal([5, 5, 40, 5, 5, 5, 5, 5], 100))
        self.assertFalse(gate.is_resting())

    def test_a_tilted_arm_is_not_rest_for_models_that_read_the_motion_sensor(self):
        gate = calibration.RestGate(self.cal)
        gate.push(signal(5, 100, roll=40.0))
        self.assertTrue(gate.is_resting(use_imu=False))
        self.assertFalse(gate.is_resting(use_imu=True))


class PageTests(unittest.TestCase):
    def setUp(self):
        self.window = MainWindow(load_config(), Settings(Path(tempfile.mkdtemp()) / "s.json"))
        self.window.show()
        self.window.go_to("armband")
        self.addCleanup(self._close)
        self.page = self.window.pages["armband"]

    def _close(self):
        self.window.close_ready = True
        self.window.close()

    def _run(self, rest, squeeze):
        self.page.on_state(LinkState.STREAMING.value, "Streaming")
        self.page.toggle_calibration()
        while self.page.calibrating:
            phase = self.page.CALIBRATION_STEPS[self.page._cal_step][0]
            if phase in ("rest", "squeeze"):
                self.window.bridge.frames.emit(rest if phase == "rest" else squeeze)
            self.page._calibration_tick()

    def test_needs_a_live_connection(self):
        self.assertFalse(self.page.calibrate_btn.isEnabled())
        self.page.toggle_calibration()
        self.assertFalse(self.page.calibrating)

    def test_a_good_run_installs_the_gate_and_disconnecting_removes_it(self):
        self._run(signal(5), signal(80))
        self.assertIsNotNone(self.window.rest_gate)
        self.assertIn("All 8 channels", self.page.cal_banner.text.text())
        self.page.on_state(LinkState.IDLE.value, "Disconnected")
        self.assertIsNone(self.window.rest_gate)
        self.assertFalse(self.page.calibrate_btn.isEnabled())

    def test_a_failed_run_explains_and_installs_nothing(self):
        self._run(signal(5), signal(5))
        self.assertIsNone(self.window.rest_gate)
        self.assertIn("channels responded", self.page.cal_banner.text.text())

    def test_leaving_the_page_cancels(self):
        self.page.on_state(LinkState.STREAMING.value, "Streaming")
        self.page.toggle_calibration()
        self.window.go_to("control")
        self.assertFalse(self.page.calibrating)


if __name__ == "__main__":
    unittest.main()
