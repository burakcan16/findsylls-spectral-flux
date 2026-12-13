import io
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

# ARPABET unlu fonemleri (her biri bir hece cekirdegine karsilik gelir)
ARPABET_VOWELS = {
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY", "OW",
    "OY", "UH", "UW",
}


def is_vowel_phoneme(phoneme: str) -> bool:
    if not phoneme:
        return False
    base = "".join(ch for ch in phoneme.upper() if not ch.isdigit())
    return base in ARPABET_VOWELS


def extract_vocalic_intervals(phonemes: List[Dict]) -> List[Tuple[float, float]]:
    """MFA fonem hizalamasindan unlu (hece cekirdegi) araliklarini cikarir."""
    intervals: List[Tuple[float, float]] = []
    for p in phonemes:
        if is_vowel_phoneme(p.get("phoneme", "")):
            start = float(p["start"])
            end = float(p["end"])
            if end > start:
                intervals.append((start, end))
    return intervals


def load_librispeech_subset(
    parquet_path: str | Path,
    num_samples: int = 300,
    seed: int = 42,
    min_duration: float = 2.0,
    max_duration: float = 12.0,
) -> List[Dict]:
    """
    LibriSpeech train-clean-100 parquet dosyasindan sabit ve tekrarlanabilir
    bir alt kume yukler.
    """
    pf = pq.ParquetFile(parquet_path)
    table = pf.read(columns=["id", "sex", "transcript", "audio", "phonemes"])
    rows = table.to_pylist()

    candidates = []
    for row in rows:
        intervals = extract_vocalic_intervals(row["phonemes"])
        if len(intervals) < 3:
            continue
        dur = intervals[-1][1]
        if min_duration <= dur <= max_duration:
            candidates.append((row, intervals))

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(candidates), size=min(num_samples, len(candidates)), replace=False)
    idx = np.sort(idx)

    dataset = []
    for i in idx:
        row, intervals = candidates[int(i)]
        audio_bytes = row["audio"]["bytes"]
        waveform, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)
        dataset.append(
            {
                "id": row["id"],
                "sex": row["sex"],
                "transcript": row["transcript"],
                "audio": waveform,
                "sr": int(sr),
                "duration": len(waveform) / float(sr),
                "vocalic_intervals": intervals,
            }
        )
    return dataset


def add_white_noise_snr(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Sinyale hedeflenen SNR (dB) seviyesinde beyaz Gauss gurultusu ekler."""
    sig_power = float(np.mean(audio.astype(np.float64) ** 2))
    if sig_power <= 1e-12:
        return audio.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return (audio + noise).astype(np.float32)


def export_demo_samples(dataset: List[Dict], out_dir: str | Path, count: int = 6) -> None:
    """Sunumdaki canli demo icin hazir .wav dosyalari ve referans etiketlerini kaydeder."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    metadata = []

    # Farkli uzunluklarda temiz ornekler sec
    selected = sorted(dataset[:60], key=lambda d: d["duration"])
    picks = [selected[i] for i in np.linspace(0, len(selected) - 1, count, dtype=int)]
    rng = np.random.default_rng(123)

    for idx, item in enumerate(picks, start=1):
        wav_name = f"ornek_{idx}_{item['id']}.wav"
        sf.write(out_path / wav_name, item["audio"], item["sr"])
        metadata.append(
            {
                "file": wav_name,
                "id": item["id"],
                "sex": item["sex"],
                "duration": round(item["duration"], 2),
                "transcript": item["transcript"],
                "num_syllables": len(item["vocalic_intervals"]),
                "vocalic_intervals": item["vocalic_intervals"],
                "snr_db": None,
            }
        )

    # Bir tane de 5 dB gurultulu hazir ornek ekle
    noisy_item = picks[1]
    noisy_audio = add_white_noise_snr(noisy_item["audio"], snr_db=5.0, rng=rng)
    noisy_name = f"ornek_gurultulu_5dB_{noisy_item['id']}.wav"
    sf.write(out_path / noisy_name, noisy_audio, noisy_item["sr"])
    metadata.append(
        {
            "file": noisy_name,
            "id": noisy_item["id"] + "_5dB",
            "sex": noisy_item["sex"],
            "duration": round(noisy_item["duration"], 2),
            "transcript": noisy_item["transcript"] + " [5 dB Gurultulu]",
            "num_syllables": len(noisy_item["vocalic_intervals"]),
            "vocalic_intervals": noisy_item["vocalic_intervals"],
            "snr_db": 5.0,
        }
    )

    (out_path / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
