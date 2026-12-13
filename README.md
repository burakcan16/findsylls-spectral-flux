# Konuşma Sinyalinde Otomatik Hece Çekirdeği Tespiti (`findsylls` + PyTorch Spektral Akış)

**EEM5006 Sayısal Ses İşleme — Final Projesi**  
**Öğrenci:** Burak Can Şahan (`26434981020`)

Bu depo, Interspeech 2026 konferansında yayımlanan açık kaynaklı [`findsylls`](https://github.com/hjvm/findsylls) araç kutusundaki klasik hece çekirdeği tespit yöntemlerini (**SBS**, **RMS**, **Hilbert**) **LibriSpeech `train-clean-100`** alt kümesi (300 kayıt, 42,5 dk, 9868 gerçek hece çekirdeği) üzerinde değerlendirmekte ve buna ek olarak sıfırdan **PyTorch** ile geliştirilen **Spektral Akış + Enerji** tabanlı uyarlanabilir hece çekirdeği tespit yöntemini sunmaktadır.

---

## Özet Deney Sonuçları (300 Kayıt, ±50 ms Tolerans)

| Yöntem | Temiz F1 (%) | Temiz MAE | 10 dB F1 (%) | 5 dB F1 (%) | 0 dB F1 (%) | 0 dB MAE | Süre (ms/kayıt) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SBS (`findsylls`) | **91,13** | 4,93 | 89,31 | 84,82 | 72,42 | 13,83 | **2,11** |
| RMS (`findsylls`) | 84,86 | 4,47 | 85,51 | 85,64 | 84,57 | 4,44 | 9,91 |
| Hilbert (`findsylls`) | 86,71 | **3,84** | 86,60 | 86,06 | 84,41 | 6,50 | 14,01 |
| **Spektral Akış + Enerji (Önerilen)** | **90,01** | **3,91** | **89,95** | **88,95** | **85,02** | **4,26** | **4,09** |

- **Temiz konuşmada:** %90,01 F1 skoru ile SBS'ye çok yakın doğruluk ve SBS'ye göre **%20,7 daha düşük hece sayım hatası** (3,91 vs. 4,93 MAE).
- **Gürültülü konuşmada:** 10, 5 ve 0 dB SNR seviyelerinin tamamında **1. sıra**; 0 dB SNR'de SBS'ye karşı **+12,60 puan F1 üstünlüğü**.
- **Hız:** CPU üzerinde kayıt başına ortalama **4,09 ms** (RTF = 0,0005, gerçek zamandan ~2000× hızlı).

---

## Kurulum

```bash
git clone https://github.com/burakcan16/findsylls-spectral-flux.git
cd findsylls-spectral-flux
pip install -r requirements.txt
```

## Canlı Python Demosunu Çalıştırma

Sunumdaki etkileşimli demo arayüzü (hazır örnek seçme, `.wav`/`.flac` yükleme, mikrofon kaydı ve canlı SNR gürültü testi):

```bash
python -m streamlit run demo/app.py
```

Hazır örnek ses dosyaları `demo_samples/` klasöründedir.

## Deneyleri Tekrar Çalıştırma

```bash
python experiments/run_experiments.py
```

Çıktılar `results/summary_clean.csv`, `results/summary_snr.csv` ve `results/figures/` altına kaydedilir.

## Klasör Yapısı

```text
findsylls-spectral-flux/
├── src/
│   ├── spectral_flux.py        # Sıfırdan PyTorch Spektral Akış + Enerji yöntemi
│   ├── baselines.py            # findsylls referans yöntemleri (SBS, RMS, Hilbert)
│   ├── dataset.py              # LibriSpeech + MFA ünlü çekirdekleri + SNR gürültü
│   └── metrics.py              # ±50 ms F1, Precision, Recall, MAE, TER, RTF
├── experiments/
│   └── run_experiments.py      # 300 kayıt üzerinde tam kıyaslama + grafik üretimi
├── demo/
│   └── app.py                  # Etkileşimli Streamlit canlı demo uygulaması
├── demo_samples/               # Canlı demo için 7 hazır .wav dosyası + metadata.json
├── results/                    # Deney CSV tabloları ve yüksek çözünürlüklü grafikler
├── paper/                      # IEEE 2 sütun LaTeX (main.tex) ve 5 sayfalık PDF raporu
├── presentation/               # Türkçe sunum (.pptx) ve konuşma notları
└── requirements.txt
```
