# EEM5006 Final Projesi — Slayt Slayt Konuşma Notları (16 Slayt)

### Slayt 1: Kapak
Merhaba hocam, ben Burak Can Şahan. Bugün Interspeech 2026'daki findsylls çalışmasını ve buna ek olarak sıfırdan PyTorch ile geliştirdiğim Spektral Akış + Enerji yöntemini sunacağım. Sunum sonunda canlı Python demosunu da göstereceğim.

### Slayt 2: Sunum Akışı
Sunum 4 bölümden oluşuyor: Problem ve findsylls makalesi, önerdiğimiz PyTorch yöntemi, 300 kayıtlık deney ve gürültü sonuçları, son olarak da canlı Python / Colab demosu.

### Slayt 3: Problem Nedir?
Bu çalışma konuşmayı yazıya çevirmiyor; sadece hecelerin en güçlü merkezlerinin zamanlarını buluyor. Ünlüler 300-3000 Hz'de güçlü, s/f/ş gibi ünsüzler ise 3 kHz üstünde yoğunlaşıyor.

### Slayt 4: Görsel Anlatım
Üstte ham ses dalgası, altta bu sesten çıkarılan yumuşak zarf eğrisi var. Kırmızı noktalar 5 hece çekirdeği, yeşil çizgiler ise hece sınırları.

### Slayt 5: findsylls Makalesi
Seçtiğim Interspeech 2026 makalesi findsylls. Dağınık hece bulma kodlarını tek Python aracında toplayıp zarf çıkarma ve tepe bulma olarak ikiye ayırmış. Biz buradaki SBS, RMS ve Hilbert yöntemlerini referans aldık.

### Slayt 6: SBS Nasıl Çalışır?
SBS dört adımda çalışır: 256 örneklik pencereyle 10 ms kayarak frekanslara bakar, 3 kHz altından üstünü çıkarır, negatifleri sıfırlayıp yumuşatır ve tepeleri hece çekirdeği olarak işaretler.

### Slayt 7: 3 Referans ve Zayıflık
Aynı 5 heceli kayıtta 3 yöntemi kendi kartının hemen altında görüyoruz: SBS temizde 5/5 ama gürültüde çöküyor; RMS çok yanlış alarm veriyor (10/5); Hilbert yavaş (14 ms). Bu yüzden yeni yöntemimizi geliştirdik.

### Slayt 8: Önerilen Yöntem
Önerilen yöntemimiz hem ünlü bandı enerjisine (mavi) hem de ani spektral canlanmaya (turuncu) ortak bakıyor. İkisini kırmızı eğride birleştirip siyah noktalı otomatik MAD eşiğinin üstündekileri hece sayıyoruz.

### Slayt 9: 3 Temel Formül
Burada Slayt 8'deki 3 adımın formüllerini görüyoruz; takılırsan doğrudan sağdaki açıklamayı okuyabilirsin.

### Slayt 10: Veri Seti
LibriSpeech train-clean-100 kümesinden sabit tohumla 300 kayıt (42,5 dk, 9.868 gerçek hece) seçtik. Aynı 300 kaydı temiz ve 4 farklı SNR gürültü seviyesinde test ettik.

### Slayt 11: Değerlendirme Metrikleri
±50 ms kuralıyla doğru tespit, yanlış alarm ve kaçırmaları saydık. Ana başarı ölçütlerimiz F1 skoru, kayıt başına hece sayım hatası (MAE) ve çalışma süresi (ms).

### Slayt 12: Örnek Kayıt
12 gerçek heceli bu kayıtta SBS 10 hece bulurken, önerilen yöntemimiz 11 heceyi doğru konumlarda yakalıyor ve sessiz yerlerde hiç yanlış alarm vermiyor.

### Slayt 13: Temiz Sonuçlar
Temiz konuşmada önerilen yöntem %90,01 F1 ile RMS ve Hilbert'i geçiyor, SBS'ye ise 1 puan mesafede. Sayım hatası MAE'de ise SBS'den %20,7 daha iyiyiz (3,91 vs 4,93).

### Slayt 14: Gürültü Dayanımı
En güçlü bulgumuz burada: soldan sağa gürültü arttıkça SBS %72,4'e çökerken bizim yöntemimiz 10, 5 ve 0 dB'nin tamamında 1. sırada kalıp 0 dB'de +12,6 puan fark atıyor.

### Slayt 15: Hız ve Hata Analizi
CPU'da kayıt başına 4,09 ms ile gerçek zamandan ~2000 kat hızlıyız. Kalan hatalar hızlı konuşmada birleşen heceler (FN) ve 0 dB sessiz boşluk tepeleri (FP); gelecekte başa basit bir sessizlik filtresi eklenerek azaltılabilir.

### Slayt 16: Özet ve Canlı Demo Geçişi
Özetle hem temiz konuşmada düşük sayım hatası hem de 0 dB gürültüde +12,6 puan üstünlük sağlayan hızlı bir PyTorch yöntemi geliştirdik. Şimdi canlı Python demosuna geçip 4 yöntemi gerçek ses üzerinde görelim.
