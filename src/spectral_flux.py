from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks


class SpectralFluxEnergyDetector(nn.Module):
    """
    Onerilen PyTorch Yontemi: Spektral Akis + Konusma Bandi Enerjisi
    ---------------------------------------------------------------
    Girdi : 16 kHz ses sinyali (audio)
    Cikti : Tespit edilen hece cekirdeklerinin zamanlari (saniye) ve ara grafik egrileri

    Genel Akis:
      1) Sesi 25 ms'lik pencerelere bolup PyTorch torch.stft ile frekans haritasi cikar.
      2) Unlulerin oldugu 300-3000 Hz enerjisinden ust bandin (3000-7500 Hz) sadece %45'ini cikar.
      3) Bir onceki 10 ms'ye gore ani frekans artisi (Pozitif Spektral Akis) hesapla.
      4) Enerji ve Spektral Akis egrilerini tek bir birlesik egride birlestir.
      5) Kaydin kendi gurultusune uyan otomatik esik (yerel ortalama + MAD) ustundeki tepeleri sec.
    """

    def __init__(
        self,
        # --- SABITLER VE AYARLAR ---
        n_fft: int = 512,               # Fourier donusumu noktasi (frekans cozunurlugu)
        win_length: int = 400,          # Tek bir pencerenin uzunlugu: 400 ornek = 25 ms (16 kHz'de)
        hop_length: int = 160,          # Pencereyi her adimda saga kaydirma: 160 ornek = 10 ms
        low_hz: float = 300.0,          # Unlu bandi alt siniri (300 Hz alti oda ugultusu atilir)
        mid_hz: float = 3000.0,         # Unlu bandi ust siniri (unluler 300-3000 Hz arasinda gucludur)
        high_hz: float = 7500.0,        # Ust bant siniri (s, s, f gibi surtunmeli unsuzler ve gurultu)
        flux_weight: float = 0.28,      # Spektral akisin birlesik egrideki agirligi (%28 akis, %72 enerji)
        smooth_frames: int = 7,         # Egrideki kucuk tirtiklari yumusatmak icin pencere (7 kare = 70 ms)
        local_win_frames: int = 31,     # Yerel ortalama esigi icin pencere (31 kare = 310 ms)
        local_weight: float = 0.32,     # Yerel ortalamanin esik icindeki katsayisi
        local_offset: float = 0.04,     # Yerel esige eklenen kucuk guvenlik tabani
        mad_scale: float = 0.30,        # Genel gurultu tabani (MAD) katsayisi (buyudukce esik yukselir)
        min_prominence: float = 0.035,  # Bir tepenin hece sayilmasi icin gereken en az belirginlik
        min_syllable_dist_s: float = 0.082,  # Iki hece arasindaki en kisa sure (82 ms)
        device: str = "cpu",            # Calisma cihazi ('cpu' veya 'cuda')
    ):
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.low_hz = low_hz
        self.mid_hz = mid_hz
        self.high_hz = high_hz
        self.flux_weight = flux_weight
        self.smooth_frames = smooth_frames
        self.local_win_frames = local_win_frames
        self.local_weight = local_weight
        self.local_offset = local_offset
        self.mad_scale = mad_scale
        self.min_prominence = min_prominence
        self.min_syllable_dist_s = min_syllable_dist_s
        self.device = torch.device(device)

        # Pencere kenarlarindaki ani kesilmeyi yumusatan Hann penceresi
        self.register_buffer("window", torch.hann_window(win_length, device=self.device))

        # 7 orneklik 1B Gaussian yumusatma filtresi (tirtiklari temizler)
        ax = torch.linspace(-2.0, 2.0, smooth_frames, device=self.device)
        gauss = torch.exp(-0.5 * ax ** 2)
        gauss = gauss / gauss.sum()
        self.register_buffer("smooth_kernel", gauss.view(1, 1, -1))

    def _smooth_1d(self, x: torch.Tensor) -> torch.Tensor:
        """1 boyutlu egriyi PyTorch conv1d (Gaussian filtre) ile yumusatir."""
        pad = self.smooth_frames // 2
        x_3d = x.view(1, 1, -1)
        x_pad = F.pad(x_3d, (pad, pad), mode="reflect")
        return F.conv1d(x_pad, self.smooth_kernel).view(-1)

    @staticmethod
    def _robust_normalize(x: torch.Tensor) -> torch.Tensor:
        """Egriyi %5-%99 yuzdelikleriyle [0, 1] araligina olcekler (aykiri tepelere dayanikli)."""
        lo = torch.quantile(x, 0.05)
        hi = torch.quantile(x, 0.99)
        denom = torch.clamp(hi - lo, min=1e-8)
        return torch.clamp((x - lo) / denom, 0.0, 1.0)

    @torch.no_grad()
    def forward(self, audio: np.ndarray, sr: int) -> Dict:
        # Sesi PyTorch tensorune cevir ve ortalamayi (DC bileseni) cikar
        wav = torch.as_tensor(audio, dtype=torch.float32, device=self.device)
        if wav.ndim > 1:
            wav = wav.mean(dim=-1)
        wav = wav - wav.mean()

        # --- ADIM 1: STFT (Frekans Haritasi) ve Logaritmik Sikistirma ---
        stft_out = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        mag = torch.abs(stft_out)          # Genlik spektrogrami: (Frekans x Zaman)
        log_mag = torch.log1p(10.0 * mag)  # ln(1 + 10|X|): kisik heceleri gorunur yapar

        # Frekans eksenini olustur ve iki banda bol (300-3000 Hz vs 3000-7500 Hz)
        freqs = torch.linspace(0.0, sr / 2.0, mag.shape[0], device=self.device)
        vocal_mask = (freqs >= self.low_hz) & (freqs <= self.mid_hz)
        high_mask = (freqs > self.mid_hz) & (freqs <= min(self.high_hz, sr / 2.0))

        # --- ADIM 2: Konusma Bandi Enerji Kontrasti (Mavi Cizgi) ---
        vocal_energy = log_mag[vocal_mask].mean(dim=0)
        high_energy = log_mag[high_mask].mean(dim=0) if high_mask.any() else torch.zeros_like(vocal_energy)
        # Ust bandin tamamini degil sadece 0.45'ini cikar -> 's, s' silinir ama gurultude hece cokmez
        band_energy = torch.clamp(vocal_energy - 0.45 * high_energy, min=0.0)

        # --- ADIM 3: Pozitif Spektral Akis / Ani Canlanma (Turuncu Cizgi) ---
        diff = log_mag[vocal_mask, 1:] - log_mag[vocal_mask, :-1]  # Simdiki kare - onceki kare
        pos_diff = F.relu(diff)                                    # Sadece pozitif yukselisleri al
        flux = torch.sqrt((pos_diff ** 2).mean(dim=0) + 1e-12)     # RMS benzeri artis siddeti
        flux = F.pad(flux, (1, 0), value=0.0)                      # Ilk kare icin basa 0 ekle

        # Iki egriyi yumusat ve [0, 1] araligina getir
        e_smooth = self._robust_normalize(self._smooth_1d(band_energy))
        f_smooth = self._robust_normalize(self._smooth_1d(flux))

        # Spektral akis hece basinda tepe yapar; hece ortasina hizalamak icin 2 kare (~20 ms) saga kaydir
        f_aligned = F.pad(f_smooth[:-2], (2, 0), value=0.0) if f_smooth.numel() > 2 else f_smooth

        # --- ADIM 4: Birlesik Hece Belirginlik Egrisi (Kirmizi Cizgi) ---
        combined = (1.0 - self.flux_weight) * e_smooth + self.flux_weight * (e_smooth * f_aligned + 0.5 * f_aligned)
        combined = self._robust_normalize(self._smooth_1d(combined))

        # --- ADIM 5: Uyarlanabilir Esik (Siyah Noktali Cizgi) ve Tepe Secimi ---
        # 5a. Yerel kayan ortalama (310 ms pencere, PyTorch avg_pool1d ile)
        pad_loc = self.local_win_frames // 2
        c_3d = combined.view(1, 1, -1)
        local_mean = F.avg_pool1d(
            F.pad(c_3d, (pad_loc, pad_loc), mode="reflect"),
            kernel_size=self.local_win_frames,
            stride=1,
        ).view(-1)

        # 5b. Genel gurultu tabani (Medyan + 0.30 * MAD)
        med = torch.median(combined)
        mad = torch.median(torch.abs(combined - med)) + 1e-6
        global_floor = med + self.mad_scale * mad

        # Iki esikten hangisi buyukse onu kullan
        adaptive_thresh = torch.maximum(self.local_weight * local_mean + self.local_offset, global_floor)

        # Grafik ve tepe bulma icin NumPy'a aktar
        comb_np = combined.cpu().numpy()
        thresh_np = adaptive_thresh.cpu().numpy()
        e_np = e_smooth.cpu().numpy()
        f_np = f_smooth.cpu().numpy()

        # Her karenin zaman karsiligini (saniye) hesapla
        n_frames = len(comb_np)
        times = (np.arange(n_frames) * self.hop_length) / float(sr)
        dt = self.hop_length / float(sr)
        min_dist_frames = max(1, int(round(self.min_syllable_dist_s / dt)))

        # Esik ustunde kalan, en az 82 ms aralikli ve belirgin tepeleri hece cekirdegi olarak sec
        peaks, _ = find_peaks(
            comb_np,
            distance=min_dist_frames,
            prominence=self.min_prominence,
            height=thresh_np,
        )

        nuclei = [float(times[p]) for p in peaks]
        return {
            "nuclei": nuclei,                                        # Bulunan hece zamanlari (saniye)
            "envelope": comb_np,                                     # Kirmizi birlesik egri
            "energy_curve": e_np,                                    # Mavi enerji egrisi
            "flux_curve": f_np,                                      # Turuncu spektral akis egrisi
            "adaptive_threshold": thresh_np,                         # Siyah noktali otomatik esik
            "times": times.astype(np.float32),                       # Zaman ekseni (saniye)
            "spectrogram_db": (20.0 * torch.log10(mag + 1e-6)).cpu().numpy(),
            "freqs": freqs.cpu().numpy(),
        }
