"""Data pipeline: load, synchronise, window, split and normalise the tool-tracking IMU data.

Pipeline (per measurement):
    1. Load accelerometer (~102 Hz), gyroscope (~102 Hz) and magnetometer (~155 Hz).
    2. Upsample ACC and GYR onto the magnetometer timeline (linear interpolation);
       labels are carried over with nearest-neighbour interpolation.
    3. Optionally add 13 MFCCs computed from the 8 kHz microphone signal, with the
       hop length chosen so one MFCC frame lines up with one IMU sample.
    4. Cut 0.2 s windows with 50 % overlap and assign one label per window.

The train/test split is grouped by measurement, so windows from the same recording
never appear in both sets. Labels are encoded to 0..K-1 here, once, so every
downstream component (models, Captum targets, plots) uses the same indices.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.interpolate
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from datatools import ACC, GYR, MAG, DataTypes, Measurement, MeasurementDataReader, Tool
from fhgutils import Segment, filter_labels, one_label_per_window
from seglearn.base import TS_Data
from seglearn.pipe import Pype

IMU_CHANNELS = [f"{s}_{a}" for s in ("ACC", "GYR", "MAG") for a in "xyz"]
N_MFCC = 13
MFCC_CHANNELS = [f"MFCC_{i}" for i in range(N_MFCC)]
TRASH_LABEL = -1
UNDEFINED_LABEL = 8


@dataclass
class Recording:
    """One synchronised measurement: ``data`` is (T, 1 + channels) with time in column 0."""

    measurement_id: str
    data: np.ndarray
    labels: np.ndarray


@dataclass
class WindowedDataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    channel_names: list[str]
    sample_rate: float
    test_measurements: list[str] = field(default_factory=list)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_channels(self) -> int:
        return len(self.channel_names)

    def summary(self) -> str:
        return (
            f"train {self.X_train.shape}, val {self.X_val.shape}, test {self.X_test.shape} | "
            f"{self.n_classes} classes, {self.n_channels} channels, "
            f"test measurement(s): {', '.join(self.test_measurements)}"
        )


def _interp(src_time: np.ndarray, values: np.ndarray, target_time: np.ndarray, kind: str) -> np.ndarray:
    """Interpolate ``values`` sampled at ``src_time`` onto ``target_time`` (duplicate stamps removed)."""
    _, unique = np.unique(src_time, return_index=True)
    f = scipy.interpolate.interp1d(src_time[unique], values[unique], axis=0, kind=kind, fill_value="extrapolate")
    return f(target_time)


def _mfcc_on_timeline(mic_ts: np.ndarray, target_time: np.ndarray, target_rate: float) -> np.ndarray:
    """13 MFCCs from the microphone signal, aligned to ``target_time``. Returns (T, 13)."""
    import librosa

    audio_time, audio = mic_ts[:, 0], mic_ts[:, 1].astype(float)
    audio_sr = int(round(1.0 / np.mean(np.diff(audio_time))))
    hop = int(audio_sr / target_rate)
    mfcc = librosa.feature.mfcc(y=audio, sr=audio_sr, n_mfcc=N_MFCC, n_fft=2048, hop_length=hop).T
    mfcc_time = librosa.frames_to_time(np.arange(len(mfcc)), sr=audio_sr, hop_length=hop) + audio_time[0]
    return _interp(mfcc_time, mfcc, target_time, kind="nearest")


def load_recordings(data_dir: str | Path, tool: str = "electric_screwdriver", use_audio: bool = False):
    """Load and synchronise all measurements of ``tool``.

    Returns ``(recordings, class_map, channel_names)`` where ``class_map`` maps the
    dataset's label ids to class names.
    """
    reader = MeasurementDataReader(source=str(data_dir))

    def query(dtype):
        return reader.query(query_type=Measurement).filter_by(Tool == tool, DataTypes == dtype).get()

    acc, gyr, mag = query(ACC), query(GYR), query(MAG)
    sources = [acc, gyr, mag]
    if use_audio:
        from datatools import MIC

        mic = query(MIC)
        sources.append(mic)
    ids = sorted(set.intersection(*(set(s.keys()) for s in sources)))

    recordings = []
    for mid in ids:
        acc_ts, gyr_ts, mag_ts = acc[mid].acc.ts, gyr[mid].gyr.ts, mag[mid].mag.ts
        t = mag_ts[:, 0]  # reference timeline: magnetometer, the fastest IMU sensor
        parts = [
            t[:, None],
            _interp(acc_ts[:, 0], acc_ts[:, 1:], t, kind="linear"),
            _interp(gyr_ts[:, 0], gyr_ts[:, 1:], t, kind="linear"),
            mag_ts[:, 1:],
        ]
        if use_audio:
            rate = 1.0 / np.mean(np.diff(t))
            parts.append(_mfcc_on_timeline(mic[mid].mic.ts, t, rate))
        labels = _interp(acc_ts[:, 0], acc[mid].acc.y, t, kind="nearest").astype(int)
        recordings.append(Recording(mid, np.concatenate(parts, axis=1), labels))

    class_map = {int(k): v for k, v in acc[ids[0]].classes.items()}
    channels = IMU_CHANNELS + (MFCC_CHANNELS if use_audio else [])
    return recordings, class_map, channels


def window_recordings(recordings, tool: str, window_length: float = 0.2, overlap: float = 0.5,
                      drop_labels=(TRASH_LABEL,)):
    """Segment recordings into fixed windows. Returns ``(X, y, groups, sample_rate)``.

    ``X`` is (N, L, C) without the time column, ``y`` holds the dataset label ids and
    ``groups`` the measurement id of each window.
    """
    rates = [float(1.0 / np.mean(np.diff(r.data[:, 0]))) for r in recordings]
    sample_rate = float(np.mean(rates))
    context = np.array(
        [(tool, sr, int(r.measurement_id), ["merged_sensors"], 0.0) for r, sr in zip(recordings, rates)],
        dtype=[("cls", "O"), ("sr", "f8"), ("id", "i8"), ("desc", "O"), ("height", "f8")],
    ).view(np.recarray)
    Xt = np.empty(len(recordings), dtype=object)
    yt = np.empty(len(recordings), dtype=object)
    for i, r in enumerate(recordings):
        Xt[i], yt[i] = r.data, r.labels

    pipe = Pype([("segment", Segment(window_length=window_length, overlap=overlap, enforce_size=True, n=1))])
    X_win, y_win = pipe.fit_transform(TS_Data(Xt, context), yt)
    Xt_f, Xc_f, y_f = filter_labels(labels=list(drop_labels), Xt=X_win.ts_data, Xc=X_win.context_data, y=y_win)
    y = np.asarray(one_label_per_window(y=y_f))
    return Xt_f[:, :, 1:].astype(np.float32), y, np.asarray(Xc_f["id"]), sample_rate


def prepare_dataset(data_dir: str | Path, tool: str = "electric_screwdriver", use_audio: bool = False,
                    window_length: float = 0.2, overlap: float = 0.5, drop_labels=(TRASH_LABEL,),
                    test_size: float = 0.25, val_size: float = 0.10, seed: int = 42) -> WindowedDataset:
    """Full pipeline: load -> window -> grouped split -> encode labels -> standardise."""
    recordings, class_map, channels = load_recordings(data_dir, tool, use_audio)
    X, y, groups, sr = window_recordings(recordings, tool, window_length, overlap, drop_labels)

    # Test split by measurement (no leakage between recordings); validation split stratified.
    trval, test = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(X, y, groups))
    tr, val = next(StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed).split(X[trval], y[trval]))
    tr, val = trval[tr], trval[val]

    label_ids = np.unique(y)  # sorted dataset ids -> indices 0..K-1
    encode = {lid: i for i, lid in enumerate(label_ids)}
    y_enc = np.array([encode[v] for v in y], dtype=np.int64)

    scaler = StandardScaler().fit(X[tr].reshape(-1, X.shape[2]))
    scale = lambda a: scaler.transform(a.reshape(-1, a.shape[2])).reshape(a.shape).astype(np.float32)

    return WindowedDataset(
        X_train=scale(X[tr]), y_train=y_enc[tr],
        X_val=scale(X[val]), y_val=y_enc[val],
        X_test=scale(X[test]), y_test=y_enc[test],
        class_names=[class_map.get(int(l), f"label_{l}") for l in label_ids],
        channel_names=channels,
        sample_rate=sr,
        test_measurements=sorted({f"{g:02d}" for g in groups[test]}),
    )
