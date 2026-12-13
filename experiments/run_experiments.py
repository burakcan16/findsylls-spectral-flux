import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import HAS_FINDSYLLS, run_findsylls_baseline
from src.dataset import add_white_noise_snr, export_demo_samples, load_librispeech_subset
from src.metrics import aggregate_metrics, evaluate_nuclei
from src.spectral_flux import SpectralFluxEnergyDetector

plt.rcParams["figure.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

PARQUET_PATH = ROOT.parent / "data_cache" / "train_clean_100_00.parquet"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
DEMO_DIR = ROOT / "demo_samples"


def run_benchmark(dataset, detector, snr_db=None, seed=99):
    methods = ["sbs", "rms", "hilbert", "spectral_flux"]
    per_method_res = {m: [] for m in methods}
    per_method_times = {m: [] for m in methods}
    durations = [item["duration"] for item in dataset]

    rng = np.random.default_rng(seed)
    for item in dataset:
        audio = item["audio"]
        sr = item["sr"]
        if snr_db is not None:
            audio = add_white_noise_snr(audio, snr_db, rng)
        gt = item["vocalic_intervals"]

        for m in methods:
            t0 = time.perf_counter()
            if m == "spectral_flux":
                out = detector(audio, sr)
            else:
                out = run_findsylls_baseline(audio, sr, method=m)
            dt = time.perf_counter() - t0
            per_method_times[m].append(dt)
            per_method_res[m].append(evaluate_nuclei(out["nuclei"], gt, window=0.05))

    summary = {}
    for m in methods:
        summary[m] = aggregate_metrics(per_method_res[m], per_method_times[m], durations)
    return summary, per_method_res


def make_figures(dataset, detector, clean_df, snr_df):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    etiketler = {
        "sbs": "SBS (findsylls)",
        "rms": "RMS (findsylls)",
        "hilbert": "Hilbert (findsylls)",
        "spectral_flux": "Spektral Akis + Enerji (Onerilen)",
    }
    renkler = {
        "sbs": "#1f77b4",
        "rms": "#ff7f0e",
        "hilbert": "#2ca02c",
        "spectral_flux": "#d62728",
    }

    # --- Sekil 1: Ornek bir kayitta SBS ve Bizim Yontem gorsel karsilastirmasi ---
    sample = next(d for d in dataset if 3.0 <= d["duration"] <= 4.5)
    audio, sr, gt = sample["audio"], sample["sr"], sample["vocalic_intervals"]
    sbs_out = run_findsylls_baseline(audio, sr, method="sbs")
    our_out = detector(audio, sr)
    t_wav = np.arange(len(audio)) / float(sr)

    fig, ax = plt.subplots(3, 1, figsize=(10, 6.8), sharex=True)
    ax[0].plot(t_wav, audio, lw=0.7, color="#333333")
    for s, e in gt:
        ax[0].axvspan(s, e, color="#90caf9", alpha=0.35)
    ax[0].set_ylabel("Genlik")
    ax[0].set_title(f"Ornek Kayit ({sample['id']}) — Mavi Bolgeler: Gercek Unlu (Hece Cekirdegi) Araliklari (N={len(gt)})")

    ax[1].plot(sbs_out["times"], sbs_out["envelope"], color=renkler["sbs"], lw=1.2, label="SBS Zarfi")
    for s, e in gt:
        ax[1].axvspan(s, e, color="#90caf9", alpha=0.25)
    for p in sbs_out["nuclei"]:
        ax[1].axvline(p, color=renkler["sbs"], ls="--", lw=0.9, alpha=0.8)
    ax[1].set_ylabel("SBS Zarfi")
    ax[1].set_title(f"Referans: findsylls SBS + PeakDetect (Bulunan = {len(sbs_out['nuclei'])})")
    ax[1].legend(loc="upper right", fontsize=8)

    ax[2].plot(our_out["times"], our_out["envelope"], color=renkler["spectral_flux"], lw=1.2, label="Birlesik Egri (Enerji + Akis)")
    ax[2].plot(our_out["times"], our_out["adaptive_threshold"], color="black", ls=":", lw=1.1, label="Uyarlanabilir Esik")
    for s, e in gt:
        ax[2].axvspan(s, e, color="#90caf9", alpha=0.25)
    for p in our_out["nuclei"]:
        ax[2].axvline(p, color=renkler["spectral_flux"], ls="--", lw=0.9, alpha=0.8)
    ax[2].set_xlabel("Zaman (s)")
    ax[2].set_ylabel("Belirginlik")
    ax[2].set_title(f"Onerilen Yontem: Spektral Akis + Enerji (Bulunan = {len(our_out['nuclei'])})")
    ax[2].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_ornek_karsilastirma.png", dpi=180)
    plt.close()

    # --- Sekil 2: Temiz veri setinde Precision, Recall, F1 ve MAE ---
    methods = ["sbs", "rms", "hilbert", "spectral_flux"]
    x = np.arange(len(methods))
    w = 0.25

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for i, metrik in enumerate(["Precision", "Recall", "F1"]):
        vals = [clean_df.loc[m, metrik] * 100.0 for m in methods]
        bars = a1.bar(x + (i - 1) * w, vals, width=w, label=metrik)
        for b, v in zip(bars, vals):
            a1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    a1.set_xticks(x)
    a1.set_xticklabels([etiketler[m].replace(" ", "\n") for m in methods], fontsize=8)
    a1.set_ylabel("Basari (%)")
    a1.set_ylim(0, 118)
    a1.set_title("Temiz Konusma (+-50 ms Tolerans)")
    a1.legend(loc="upper center", ncol=3, fontsize=8.2)

    maes = [clean_df.loc[m, "MAE"] for m in methods]
    bars2 = a2.bar(x, maes, color=[renkler[m] for m in methods], width=0.52)
    for b, v in zip(bars2, maes):
        a2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    a2.set_xticks(x)
    a2.set_xticklabels([etiketler[m].replace(" ", "\n") for m in methods], fontsize=8)
    a2.set_ylim(0, 5.8)
    a2.set_ylabel("Ortalama Mutlak Sayim Hatasi (MAE)")
    a2.set_title("Hece Sayim Hatasi (Dusuk Daha Iyi)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_temiz_metrikler.png", dpi=180)
    plt.close()

    # --- Sekil 3: Gurultu Dayanimi (F1 ve MAE vs SNR) ---
    snr_order = ["Temiz", "20 dB", "10 dB", "5 dB", "0 dB"]
    fig, (b1, b2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for m in methods:
        sub = snr_df[snr_df["Method"] == m].set_index("SNR").loc[snr_order]
        lw = 2.4 if m == "spectral_flux" else 1.6
        mk = "o" if m == "spectral_flux" else "s"
        b1.plot(snr_order, sub["F1"] * 100.0, marker=mk, lw=lw, color=renkler[m], label=etiketler[m])
        b2.plot(snr_order, sub["MAE"], marker=mk, lw=lw, color=renkler[m], label=etiketler[m])

    b1.set_title("Gurultu Dayanimi: F1 Skoru (%)")
    b1.set_xlabel("SNR Seviyesi")
    b1.set_ylabel("F1 (%)")
    b1.legend(fontsize=7.8)

    b2.set_title("Gurultu Dayanimi: Sayim Hatasi (MAE)")
    b2.set_xlabel("SNR Seviyesi")
    b2.set_ylabel("MAE (Hece)")
    b2.legend(fontsize=7.8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_gurultu_dayanimi.png", dpi=180)
    plt.close()

    # --- Sekil 4: Calisma Suresi vs F1 ---
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    times = [clean_df.loc[m, "MeanTime_ms"] for m in methods]
    f1s = [clean_df.loc[m, "F1"] * 100.0 for m in methods]
    for m, tm, f1v in zip(methods, times, f1s):
        ax.scatter(tm, f1v, s=130, color=renkler[m], label=etiketler[m], zorder=3)
        ax.annotate(f"{etiketler[m]}\n({tm:.1f} ms, {f1v:.1f}%)", (tm, f1v),
                    textcoords="offset points", xytext=(8, -4), fontsize=7.8)
    ax.set_xlabel("Ortalama Calisma Suresi (ms / kayit)")
    ax.set_ylabel("Temiz F1 (%)")
    ax.set_title("Hiz ve Dogruluk Dengesi (300 Kayit Ortalamasi)")
    ax.set_xlim(0, max(times) * 1.45)
    ax.set_ylim(84.2, 92.2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_hiz_vs_f1.png", dpi=180)
    plt.close()


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"findsylls aktif mi: {HAS_FINDSYLLS}")
    print("LibriSpeech train-clean-100 alt kumesi (300 kayit) yukleniyor...")
    dataset = load_librispeech_subset(PARQUET_PATH, num_samples=300, seed=42)
    total_dur = sum(d["duration"] for d in dataset)
    total_syl = sum(len(d["vocalic_intervals"]) for d in dataset)
    print(f"Yuklendi: {len(dataset)} kayit, toplam {total_dur/60:.1f} dk, toplam {total_syl} hece cekirdegi.")

    export_demo_samples(dataset, DEMO_DIR, count=6)
    print("Demo ses dosyalari hazirlandi:", DEMO_DIR)

    detector = SpectralFluxEnergyDetector(device="cpu")

    # Temiz + 4 SNR seviyesi
    snr_levels = [("Temiz", None), ("20 dB", 20.0), ("10 dB", 10.0), ("5 dB", 5.0), ("0 dB", 0.0)]
    snr_rows = []
    clean_summary = None

    for label, snr_val in snr_levels:
        print(f"Deney kosuluyor: {label} ...")
        summary, _ = run_benchmark(dataset, detector, snr_db=snr_val)
        if snr_val is None:
            clean_summary = summary
        for m, stats in summary.items():
            row = {"SNR": label, "Method": m}
            row.update(stats)
            snr_rows.append(row)

    clean_df = pd.DataFrame.from_dict(clean_summary, orient="index")
    snr_df = pd.DataFrame(snr_rows)

    clean_df.to_csv(RESULTS_DIR / "summary_clean.csv")
    snr_df.to_csv(RESULTS_DIR / "summary_snr.csv", index=False)

    meta = {
        "num_utterances": len(dataset),
        "total_duration_s": round(total_dur, 2),
        "total_syllables": total_syl,
        "has_findsylls": HAS_FINDSYLLS,
    }
    (RESULTS_DIR / "experiment_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    make_figures(dataset, detector, clean_df, snr_df)

    print("\n=== TEMIZ VERI SETI SONUCLARI (300 Kayit, +-50 ms) ===")
    print(clean_df[["Precision", "Recall", "F1", "MAE", "TER", "MeanTime_ms", "RTF"]].round(4))
    print("\n=== GURULTU DAYANIMI (F1) ===")
    print(snr_df.pivot(index="SNR", columns="Method", values="F1").loc[["Temiz", "20 dB", "10 dB", "5 dB", "0 dB"]].round(4))


if __name__ == "__main__":
    main()
