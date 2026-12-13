import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, spectrogram
from scipy.signal.windows import hamming

# Varsa yerel findsylls kaynak kodunu kullan
_FINDSYLLS_SRC = Path(__file__).resolve().parents[2] / "tmp" / "findsylls_audit" / "src"
if _FINDSYLLS_SRC.exists() and str(_FINDSYLLS_SRC) not in sys.path:
    sys.path.insert(0, str(_FINDSYLLS_SRC))

try:
    from findsylls.envelope.sbs import spectral_band_subtraction as _fs_sbs
    from findsylls.segmentation.peakdetect_segmenter import segment_peakdetect as _fs_peakdetect
    HAS_FINDSYLLS = True
except Exception:
    HAS_FINDSYLLS = False


def _fallback_sbs(waveform: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    nfft, win_len, step = 256, 256, 160
    f, t, Sxx = spectrogram(
        waveform, fs=sr, nfft=nfft, window="hamming",
        nperseg=win_len, noverlap=win_len - step, mode="magnitude"
    )
    t = t + (nfft / sr) / 2.0
    pivot_bin = int(np.ceil(3000.0 / (sr / nfft)))
    low_e = np.sum(Sxx[1:pivot_bin, :], axis=0)
    high_e = np.sum(Sxx[pivot_bin:(nfft // 2), :], axis=0)
    diff = np.clip(low_e - high_e, 0.0, None)
    win = hamming(7)
    if diff.size <= 3 * len(win):
        env = np.convolve(diff, win / np.sum(win), mode="same")
    else:
        env = filtfilt(win, [1.0], diff)
    if env.max() > 0:
        env = env / env.max()
    return env, t


def _rms_envelope(waveform: np.ndarray, sr: int, win_ms: float = 25.0, hop_ms: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    win = int(round(sr * win_ms / 1000.0))
    hop = int(round(sr * hop_ms / 1000.0))
    if len(waveform) < win:
        waveform = np.pad(waveform, (0, win - len(waveform)))
    n_frames = 1 + (len(waveform) - win) // hop
    env = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = waveform[i * hop : i * hop + win]
        env[i] = np.sqrt(np.mean(seg ** 2) + 1e-12)
    times = (np.arange(n_frames) * hop + win / 2.0) / float(sr)
    if env.max() > 0:
        env = env / env.max()
    return env, times


def _hilbert_envelope(waveform: np.ndarray, sr: int, cutoff_hz: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    analytic = hilbert(waveform)
    amp = np.abs(analytic)
    b, a = butter(4, cutoff_hz / (sr / 2.0), btype="low")
    env = filtfilt(b, a, amp)
    env = np.clip(env, 0.0, None)
    # 100 Hz (10 ms) oranina ornekleme indirgeme
    step = max(1, int(round(sr / 100.0)))
    env_ds = env[::step]
    times = np.arange(len(env_ds)) * step / float(sr)
    if env_ds.max() > 0:
        env_ds = env_ds / env_ds.max()
    return env_ds, times


def _segment_envelope(envelope: np.ndarray, times: np.ndarray, delta: float = 0.05) -> List[Tuple[float, float, float]]:
    if HAS_FINDSYLLS:
        return _fs_peakdetect(
            envelope,
            times,
            delta=delta,
            min_syllable_dur=0.05,
            min_amplitude_threshold=0.05,
        )
    # Yedek basit tepe bulucu (findpeaks yoksa)
    from scipy.signal import find_peaks
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.01
    peaks, _ = find_peaks(envelope, distance=max(1, int(round(0.08 / dt))), prominence=delta, height=0.05)
    return [(max(0.0, float(times[p] - 0.05)), float(times[p]), float(times[p] + 0.05)) for p in peaks]


def run_findsylls_baseline(audio: np.ndarray, sr: int, method: str = "sbs") -> Dict:
    """
    findsylls referans yontemlerini (sbs, rms, hilbert) calistirir.
    Donus: {'nuclei': [...], 'segments': [...], 'envelope': ..., 'times': ...}
    """
    m = method.lower()
    if m == "sbs":
        env, times = _fs_sbs(audio, sr) if HAS_FINDSYLLS else _fallback_sbs(audio, sr)
        segs = _segment_envelope(env, times, delta=0.05)
    elif m == "rms":
        env, times = _rms_envelope(audio, sr)
        segs = _segment_envelope(env, times, delta=0.05)
    elif m == "hilbert":
        env, times = _hilbert_envelope(audio, sr)
        segs = _segment_envelope(env, times, delta=0.05)
    else:
        raise ValueError(f"Bilinmeyen baseline yontemi: {method}")

    nuclei = [float(s[1]) for s in segs]
    return {
        "nuclei": nuclei,
        "segments": segs,
        "envelope": np.asarray(env, dtype=np.float32),
        "times": np.asarray(times, dtype=np.float32),
    }
