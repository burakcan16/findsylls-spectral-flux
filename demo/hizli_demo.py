"""
EEM5006 Final Projesi — Tek Komutla Calisan Kisa Python Demosu
Kullanim:
    python demo/hizli_demo.py
"""
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import run_findsylls_baseline
from src.dataset import add_white_noise_snr
from src.metrics import evaluate_nuclei
from src.spectral_flux import SpectralFluxEnergyDetector

# 1. Hazir ornek seslerden birini yukle (demo_samples icindeki 0..6 arasi)
DEMO_DIR = ROOT / "demo_samples"
meta = json.loads((DEMO_DIR / "metadata.json").read_text(encoding="utf-8"))
ornek = meta[0]  # <-- 0: kisa ornek (2.41 s, 5 hece). 0..6 arasi degistirebilirsin
audio, sr = sf.read(DEMO_DIR / ornek["file"], dtype="float32")
gt = [tuple(x) for x in ornek["vocalic_intervals"]]

# 2. Onerilen PyTorch detektorunu hazirla (ilk isinma cagrisi)
detector = SpectralFluxEnergyDetector(device="cpu")
_ = detector(audio, sr)

def test_et(ses, etiket):
    print(f"\n=== {etiket} ({ornek['file']} | Gercek Hece = {len(gt)}) ===")
    print(f"{'Yontem':34s} | {'Bulunan':>7s} | {'Hata':>4s} | {'F1 (%)':>6s} | {'Sure(ms)':>8s}")
    print("-" * 72)
    cikti_map = {}
    for ad, key in [
        ("SBS (findsylls)", "sbs"),
        ("RMS (findsylls)", "rms"),
        ("Hilbert (findsylls)", "hilbert"),
        ("Spektral Akis + Enerji (Onerilen)", "our"),
    ]:
        t0 = time.perf_counter()
        out = detector(ses, sr) if key == "our" else run_findsylls_baseline(ses, sr, method=key)
        ms = (time.perf_counter() - t0) * 1000.0
        m = evaluate_nuclei(out["nuclei"], gt, window=0.05)
        cikti_map[key] = (out, m["F1"] * 100.0)
        print(f"{ad:34s} | {len(out['nuclei']):7d} | {m['CountError']:4d} | {m['F1']*100:6.1f} | {ms:8.2f}")
    return cikti_map

# 3. Hem Temiz hem 5 dB Gurultulu testi calistir
temiz_res = test_et(audio, "TEMIZ KONUSMA")
audio_5db = add_white_noise_snr(audio, 5.0, np.random.default_rng(42))
gurultu_res = test_et(audio_5db, "5 dB GURULTULU KONUSMA")

# 4. Ekranda SBS vs Onerilen grafigini goster (Temiz ve 5 dB)
fig, ax = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
for col_i, (baslik, res_map) in enumerate([("Temiz", temiz_res), ("5 dB Gurultu", gurultu_res)]):
    sbs_out, sbs_f1 = res_map["sbs"]
    our_out, our_f1 = res_map["our"]

    ax[0, col_i].plot(sbs_out["times"], sbs_out["envelope"], color="#1f77b4", lw=1.3)
    for s, e in gt:
        ax[0, col_i].axvspan(s, e, color="#90caf9", alpha=0.28)
    for p in sbs_out["nuclei"]:
        ax[0, col_i].axvline(p, color="#1f77b4", ls="--", lw=0.9)
    ax[0, col_i].set_title(f"{baslik} — SBS (Bulunan={len(sbs_out['nuclei'])}, F1=%{sbs_f1:.1f})")
    ax[0, col_i].grid(alpha=0.25)

    ax[1, col_i].plot(our_out["times"], our_out["envelope"], color="#c62828", lw=1.3)
    ax[1, col_i].plot(our_out["times"], our_out["adaptive_threshold"], color="black", ls=":", lw=1.1)
    for s, e in gt:
        ax[1, col_i].axvspan(s, e, color="#90caf9", alpha=0.28)
    for p in our_out["nuclei"]:
        ax[1, col_i].axvline(p, color="#c62828", ls="--", lw=0.9)
    ax[1, col_i].set_title(f"{baslik} — Onerilen (Bulunan={len(our_out['nuclei'])}, F1=%{our_f1:.1f})")
    ax[1, col_i].set_xlabel("Zaman (s)")
    ax[1, col_i].grid(alpha=0.25)

ax[0, 0].set_ylabel("SBS Zarfi")
ax[1, 0].set_ylabel("Onerilen Egri")
plt.suptitle(f"Canli Demo — {ornek['file']} (Gercek Hece = {len(gt)})", fontweight="bold")
plt.tight_layout()
plt.show()
