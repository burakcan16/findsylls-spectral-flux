from typing import Dict, List, Tuple
import numpy as np


def evaluate_nuclei(
    peaks: List[float],
    vocalic_intervals: List[Tuple[float, float]],
    window: float = 0.05,
) -> Dict:
    """
    findsylls protokolune uygun hece cekirdegi degerlendirmesi (+-50 ms pencere).
    Her unlu araligi icin en fazla bir tepe dogru pozitif (TP) sayilir;
    ayni aralikta birden fazla tepe varsa fazlaliklar yanlis pozitif (FP/Ins) olur.
    """
    matched_peaks = set()
    matched_intervals = set()
    extra_peaks = set()

    for i, (start, end) in enumerate(vocalic_intervals):
        peaks_in_range = [p for p in peaks if (start - window) <= p <= (end + window)]
        if len(peaks_in_range) == 0:
            continue
        elif len(peaks_in_range) == 1:
            matched_peaks.add(peaks_in_range[0])
            matched_intervals.add(i)
        else:
            matched_peaks.add(peaks_in_range[0])
            matched_intervals.add(i)
            extra_peaks.update(peaks_in_range[1:])

    tp = len(matched_intervals)
    fp = len(extra_peaks) + len([p for p in peaks if p not in matched_peaks and p not in extra_peaks])
    fn = len(vocalic_intervals) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ter = (fp + fn) / len(vocalic_intervals) if vocalic_intervals else 0.0
    count_err = abs(len(peaks) - len(vocalic_intervals))

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TER": ter,
        "CountError": count_err,
        "PredCount": len(peaks),
        "TrueCount": len(vocalic_intervals),
    }


def aggregate_metrics(per_file: List[Dict], elapsed_times_s: List[float], durations_s: List[float]) -> Dict:
    """Tum veri seti uzerinde mikro-F1, MAE, TER ve calisma suresi ozetini hesaplar."""
    total_tp = sum(r["TP"] for r in per_file)
    total_fp = sum(r["FP"] for r in per_file)
    total_fn = sum(r["FN"] for r in per_file)
    total_true = sum(r["TrueCount"] for r in per_file)

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    ter = (total_fp + total_fn) / total_true if total_true > 0 else 0.0
    mae = float(np.mean([r["CountError"] for r in per_file]))
    mean_ms = float(np.mean(elapsed_times_s) * 1000.0)
    rtf = float(np.sum(elapsed_times_s) / max(np.sum(durations_s), 1e-9))

    return {
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "MAE": mae,
        "TER": ter,
        "MeanTime_ms": mean_ms,
        "RTF": rtf,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
    }
