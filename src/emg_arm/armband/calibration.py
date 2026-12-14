"""Per-wearer calibration: a short relax + squeeze recording.  Pure Python + NumPy, no Qt.

It does two things and deliberately nothing more:

* checks electrode contact - which of the eight channels actually respond to a squeeze;
* learns how quiet this wearer's resting arm is, so that a relaxed arm is always treated as "rest"
  (the model is not asked, and so cannot mistake resting noise for a movement).

The signal handed to the model is never rescaled: the models were trained on raw ADC counts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

EMG_CHANNELS = 8
BLOCK = 100                   # samples per activity measurement (200 ms at 500 Hz)
MIN_SAMPLES = 750             # least usable data per phase (1.5 s at 500 Hz)
FLAT_LEVEL = 0.5              # ADC counts RMS; below this a channel is not picking up anything at all
RESPONSE_RATIO = 2.0          # squeeze must be this many times the resting level to count as responding
MIN_RESPONDING = 3            # channels that must respond for the calibration to be accepted
REST_MARGIN = 1.3             # activity threshold: at least this far above the noisiest resting moments ...
ACTIVATION_FRACTION = 0.12    # ... and this fraction of the way from resting to squeezing
IMU_REST_DEGREES = 15.0       # roll/pitch further than this from the resting pose counts as movement


class CalibrationError(ValueError):
    """The recording cannot be used; the message tells the wearer what to do."""


@dataclass(frozen=True)
class Calibration:
    rest: Tuple[float, ...]          # typical resting level per channel (RMS, ADC counts)
    squeeze: Tuple[float, ...]       # level while squeezing
    threshold: Tuple[float, ...]     # above this a channel is active
    responding: Tuple[bool, ...]
    rest_pose: Tuple[float, float]   # (roll, pitch) in degrees while relaxed

    @property
    def weak_channels(self) -> Tuple[int, ...]:
        """1-based numbers of the channels that did not respond (check their electrodes)."""
        return tuple(i + 1 for i, ok in enumerate(self.responding) if not ok)


def _levels(frames: np.ndarray) -> np.ndarray:
    """RMS around the mean of each half-overlapping block: (blocks, channels)."""
    emg = frames[:, :EMG_CHANNELS]
    return np.stack([emg[s:s + BLOCK].std(axis=0) for s in range(0, len(emg) - BLOCK + 1, BLOCK // 2)])


def analyze(rest_frames, squeeze_frames) -> Calibration:
    """``*_frames``: (samples, 8 EMG + roll, pitch, yaw), as delivered by the armband link."""
    rest_frames = np.asarray(rest_frames, dtype=np.float64)
    squeeze_frames = np.asarray(squeeze_frames, dtype=np.float64)
    for frames in (rest_frames, squeeze_frames):
        if frames.ndim != 2 or len(frames) < MIN_SAMPLES:
            raise CalibrationError("Too little data arrived. Check the connection, then calibrate again.")
    resting = _levels(rest_frames)
    rest = np.median(resting, axis=0)
    rest_peak = np.percentile(resting, 95, axis=0)
    squeeze = np.percentile(_levels(squeeze_frames), 75, axis=0)

    responding = (squeeze >= FLAT_LEVEL) & (squeeze >= RESPONSE_RATIO * np.maximum(rest, FLAT_LEVEL))
    if responding.sum() < MIN_RESPONDING:
        raise CalibrationError(
            f"Only {int(responding.sum())} of {EMG_CHANNELS} channels responded to the squeeze. Tighten the armband, "
            "make sure the electrodes touch the skin, stay relaxed during “Relax” and squeeze firmly during “Squeeze”.")

    threshold = np.maximum(rest_peak * REST_MARGIN, rest + ACTIVATION_FRACTION * np.maximum(squeeze - rest, 0.0))
    threshold = np.maximum(threshold, FLAT_LEVEL)
    pose = np.median(rest_frames[:, EMG_CHANNELS:EMG_CHANNELS + 2], axis=0)
    return Calibration(tuple(map(float, rest)), tuple(map(float, squeeze)), tuple(map(float, threshold)),
                       tuple(map(bool, responding)), (float(pose[0]), float(pose[1])))


class RestGate:
    """Watches the newest samples and says whether the wearer is clearly relaxed."""

    def __init__(self, calibration: Calibration):
        self.calibration = calibration
        self._threshold = np.asarray(calibration.threshold)
        self._recent = np.empty((0, EMG_CHANNELS + 3))

    def push(self, frames):
        frames = np.asarray(frames, dtype=np.float64)
        if frames.ndim == 2 and frames.shape[1] >= EMG_CHANNELS + 2:
            self._recent = np.concatenate([self._recent, frames[:, :EMG_CHANNELS + 3]])[-BLOCK:]

    def is_resting(self, use_imu: bool = False) -> bool:
        """``use_imu``: the model also reads the motion sensor, so a changed arm pose is not "rest" either.
        When in doubt the answer is False and the model decides, as without a calibration."""
        if len(self._recent) < BLOCK:
            return False
        if np.any(self._recent[:, :EMG_CHANNELS].std(axis=0) > self._threshold):
            return False
        if use_imu:
            pose = np.median(self._recent[:, EMG_CHANNELS:EMG_CHANNELS + 2], axis=0)
            offset = (pose - self.calibration.rest_pose + 180.0) % 360.0 - 180.0
            if np.any(np.abs(offset) > IMU_REST_DEGREES):
                return False
        return True
