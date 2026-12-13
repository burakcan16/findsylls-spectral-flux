import io
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines import run_findsylls_baseline
from src.dataset import add_white_noise_snr
from src.metrics import evaluate_nuclei
from src.spectral_flux import SpectralFluxEnergyDetector

DEMO_DIR = ROOT / "demo_samples"

st.set_page_config(page_title="Hece Çekirdeği Tespiti - Canlı Demo", layout="wide")
st.title("Konuşma Sinyalinde Otomatik Hece Çekirdeği Tespiti")
st.caption("EEM5006 Sayısal Ses İşleme Final Projesi | Burak Can Şahan (26434981020) — findsylls (SBS) vs. PyTorch Spektral Akış + Enerji")

# Hazir demo orneklerini yukle
meta_path = DEMO_DIR / "metadata.json"
demo_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []

with st.sidebar:
    st.header("1. Ses Kaynağı")
    kaynak = st.radio(
        "Girdi tipi seçin:",
        ["Hazır Örnek Ses", "Ses Dosyası Yükle (.wav/.flac)", "Mikrofon Kaydı"],
    )

    audio = None
    sr = 16000
    gt_intervals = None
    transcript = ""
    secilen_ad = ""

    if kaynak == "Hazır Örnek Ses" and demo_meta:
        secenekler = {
            f"{m['file']} ({m['duration']} s, {m['num_syllables']} hece)": m
            for m in demo_meta
        }
        secim = st.selectbox("Örnek ses seçin:", list(secenekler.keys()))
        m = secenekler[secim]
        audio, sr = sf.read(DEMO_DIR / m["file"], dtype="float32")
        gt_intervals = [tuple(x) for x in m["vocalic_intervals"]]
        transcript = m["transcript"]
        secilen_ad = m["file"]

    elif kaynak == "Ses Dosyası Yükle (.wav/.flac)":
        uploaded = st.file_uploader("Ses dosyası yükleyin", type=["wav", "flac", "ogg"])
        if uploaded is not None:
            audio, sr = sf.read(io.BytesIO(uploaded.read()), dtype="float32")
            secilen_ad = uploaded.name

    else:
        mic_audio = st.audio_input("Mikrofondan kısa bir cümle kaydedin")
        if mic_audio is not None:
            audio, sr = sf.read(io.BytesIO(mic_audio.read()), dtype="float32")
            secilen_ad = "mikrofon_kaydi.wav"

    st.divider()
    st.header("2. Gürültü Testi (Canlı)")
    snr_secim = st.select_slider(
        "Beyaz Gürültü Ekle (SNR):",
        options=["Temiz", "20 dB", "10 dB", "5 dB", "0 dB"],
        value="Temiz",
    )

    st.divider()
    st.header("3. PyTorch Yöntemi Parametreleri")
    flux_w = st.slider("Spektral Akış Ağırlığı (λ)", 0.0, 0.7, 0.28, 0.02)
    mad_s = st.slider("Uyarlanabilir Eşik (MAD katsayısı)", 0.0, 1.2, 0.30, 0.05)
    min_dist = st.slider("Minimum Hece Aralığı (ms)", 50, 150, 82, 5) / 1000.0

if audio is None:
    st.info("Soldaki menüden hazır bir örnek ses seçebilir, kendi ses dosyanızı yükleyebilir veya mikrofondan kayıt alabilirsiniz.")
    st.stop()

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# 16 kHz'den farkliysa basit yeniden ornekleme (librosa)
if sr != 16000:
    import librosa
    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000).astype(np.float32)
    sr = 16000

# Gerekirse canli gurultu ekle
if snr_secim != "Temiz":
    snr_val = float(snr_secim.split()[0])
    audio_proc = add_white_noise_snr(audio, snr_val, np.random.default_rng(42))
else:
    audio_proc = audio

# Dinleme icin wav byte'i olustur
buf = io.BytesIO()
norm_audio = audio_proc / max(float(np.max(np.abs(audio_proc))), 1e-6) * 0.9
sf.write(buf, norm_audio, sr, format="WAV")
st.subheader(f"Seçilen Kayıt: `{secilen_ad}` ({len(audio_proc)/sr:.2f} s, {sr} Hz)")
if transcript:
    st.markdown(f"**Metin:** *{transcript}*")
st.audio(buf.getvalue(), format="audio/wav")

# 4 yontemi de calistir (SBS, RMS, Hilbert, Onerilen Yontem)
detector = SpectralFluxEnergyDetector(
    flux_weight=flux_w,
    mad_scale=mad_s,
    min_syllable_dist_s=min_dist,
    device="cpu",
)

t0 = time.perf_counter()
sbs_out = run_findsylls_baseline(audio_proc, sr, method="sbs")
t_sbs = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
rms_out = run_findsylls_baseline(audio_proc, sr, method="rms")
t_rms = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
hil_out = run_findsylls_baseline(audio_proc, sr, method="hilbert")
t_hil = (time.perf_counter() - t0) * 1000.0

t0 = time.perf_counter()
our_out = detector(audio_proc, sr)
t_our = (time.perf_counter() - t0) * 1000.0

# 4 Yontem Karsilastirma Tablosu
tablo_satirlar = []
for ad, cikti, sure_ms in [
    ("SBS (findsylls)", sbs_out, t_sbs),
    ("RMS (findsylls)", rms_out, t_rms),
    ("Hilbert (findsylls)", hil_out, t_hil),
    ("Spektral Akış + Enerji (Önerilen)", our_out, t_our),
]:
    satir = {
        "Yöntem": ad,
        "Bulunan Hece": len(cikti["nuclei"]),
        "Süre (ms)": round(sure_ms, 2),
    }
    if gt_intervals is not None:
        m_res = evaluate_nuclei(cikti["nuclei"], gt_intervals, window=0.05)
        satir["Gerçek Hece"] = len(gt_intervals)
        satir["Sayım Hatası"] = m_res["CountError"]
        satir["Precision (%)"] = round(m_res["Precision"] * 100, 1)
        satir["Recall (%)"] = round(m_res["Recall"] * 100, 1)
        satir["F1 (%)"] = round(m_res["F1"] * 100, 1)
    else:
        satir["Konuşma Hızı (hece/s)"] = round(len(cikti["nuclei"]) / max(len(audio_proc) / sr, 1e-6), 2)
    tablo_satirlar.append(satir)

st.subheader("4 Yöntemin Karşılaştırma Sonuçları")
st.dataframe(pd.DataFrame(tablo_satirlar), use_container_width=True, hide_index=True)

# Ozet metrik kartlari
c1, c2, c3, c4 = st.columns(4)
c1.metric("Referans (SBS) Hece", len(sbs_out["nuclei"]), f"{t_sbs:.1f} ms")
c2.metric("Önerilen Yöntem", len(our_out["nuclei"]), f"{t_our:.1f} ms")

if gt_intervals is not None:
    m_sbs = evaluate_nuclei(sbs_out["nuclei"], gt_intervals, window=0.05)
    m_our = evaluate_nuclei(our_out["nuclei"], gt_intervals, window=0.05)
    c3.metric("Gerçek Hece Sayısı", len(gt_intervals))
    c4.metric(
        "±50 ms F1 (Önerilen vs SBS)",
        f"%{m_our['F1']*100:.1f}",
        f"{(m_our['F1'] - m_sbs['F1'])*100:+.1f} puan",
    )
else:
    c3.metric("Konuşma Hızı (Önerilen)", f"{len(our_out['nuclei'])/(len(audio_proc)/sr):.2f} hece/s")
    c4.metric("Fark (Önerilen - SBS)", f"{len(our_out['nuclei']) - len(sbs_out['nuclei']):+d} hece")

# 3 panelli karsilastirma grafigi
t_wav = np.arange(len(audio_proc)) / float(sr)
fig, ax = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True)

ax[0].plot(t_wav, audio_proc, lw=0.7, color="#333333")
if gt_intervals:
    for s, e in gt_intervals:
        ax[0].axvspan(s, e, color="#90caf9", alpha=0.35)
ax[0].set_ylabel("Genlik")
ax[0].set_title("1. Dalga Formu" + (" (Mavi bölgeler: gerçek ünlü / hece çekirdekleri)" if gt_intervals else ""))
ax[0].grid(alpha=0.25)

ax[1].plot(sbs_out["times"], sbs_out["envelope"], color="#1f77b4", lw=1.3, label="findsylls SBS Zarfı")
if gt_intervals:
    for s, e in gt_intervals:
        ax[1].axvspan(s, e, color="#90caf9", alpha=0.25)
for p in sbs_out["nuclei"]:
    ax[1].axvline(p, color="#1f77b4", ls="--", lw=1.0, alpha=0.85)
ax[1].set_ylabel("SBS Zarfı")
ax[1].set_title(f"2. Referans: findsylls SBS + PeakDetect ({len(sbs_out['nuclei'])} hece)")
ax[1].legend(loc="upper right", fontsize=8.5)
ax[1].grid(alpha=0.25)

ax[2].plot(our_out["times"], our_out["envelope"], color="#d62728", lw=1.3, label="Birleşik Eğri (Enerji + Spektral Akış)")
ax[2].plot(our_out["times"], our_out["adaptive_threshold"], color="black", ls=":", lw=1.1, label="Uyarlanabilir Eşik")
if gt_intervals:
    for s, e in gt_intervals:
        ax[2].axvspan(s, e, color="#90caf9", alpha=0.25)
for p in our_out["nuclei"]:
    ax[2].axvline(p, color="#d62728", ls="--", lw=1.0, alpha=0.85)
ax[2].set_xlabel("Zaman (s)")
ax[2].set_ylabel("Belirginlik")
ax[2].set_title(f"3. Önerilen Yöntem: Spektral Akış + Enerji ({len(our_out['nuclei'])} hece)")
ax[2].legend(loc="upper right", fontsize=8.5)
ax[2].grid(alpha=0.25)

plt.tight_layout()
st.pyplot(fig)

with st.expander("Tespit Edilen Hece Çekirdeği Zamanları (saniye)"):
    col_a, col_b = st.columns(2)
    col_a.write("**Referans (SBS):**")
    col_a.dataframe(pd.DataFrame({"Hece #": range(1, len(sbs_out["nuclei"]) + 1), "Zaman (s)": np.round(sbs_out["nuclei"], 3)}))
    col_b.write("**Önerilen Yöntem:**")
    col_b.dataframe(pd.DataFrame({"Hece #": range(1, len(our_out["nuclei"]) + 1), "Zaman (s)": np.round(our_out["nuclei"], 3)}))
