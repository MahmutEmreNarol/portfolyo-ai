# Katılım v2 Fine-tune Sonuç Raporu

## Karar

Model araştırma açısından önceki sürümlere göre daha kontrollü fiyat tahminleri üretiyor, ancak ayrılmış test döneminde yön avantajı göstermedi. Bu nedenle model dosyası korunmuş, uygulamanın varsayılan modeli yapılmış fakat alım-satım kararlarına etkisi `KRONOS_SIGNALS_ENABLED=false` ile kapatılmıştır. Sistem paper-trading modunda kalır.

## Eğitim

- Kapsam: yalnızca `katilim_hisseleri.json` içindeki hisseler
- İndirilebilen hisse: 78
- Veri: 95.523 günlük OHLCV satırı
- Tarih: 2021-08-31 – 2026-08-27
- Eğitim / doğrulama / test örnekleri: 44.812 / 9.135 / 9.206
- Pencere: 400 gün geçmiş, 5 gün tahmin
- Tokenizer: Epoch 8'de erken durdu, en iyi validation loss 0.0056
- Ana model: Epoch 6'da erken durdu
- En iyi ana model: Epoch 4, validation loss 2.8628
- Epoch 5 validation loss: 2.8633
- Epoch 6 validation loss: 2.8654

## Token tahmin metrikleri

Her bölümden deterministik seçilen 2.048 pencere ve toplam 10.240 gelecek tokenı değerlendirildi.

| Bölüm | Loss | S1 accuracy | S2 accuracy | Joint accuracy |
|---|---:|---:|---:|---:|
| Train | 2.4847 | %20,04 | %42,45 | %9,60 |
| Validation | 2.8625 | %14,74 | %38,66 | %7,79 |
| Test | 2.9765 | %14,48 | %36,87 | %7,26 |

Bu token doğrulukları finansal yön doğruluğu değildir; modelin iki aşamalı ayrık fiyat temsilini doğru üretme oranıdır.

## Ayrılmış finansal test

- Dönem: 2026-02-25 – 2026-08-26
- Hisse: 78
- Tahmin: 234 (hisse başına 3 ayrı beş günlük dönem)
- Yön doğruluğu: %47,01
- Dengeli yön doğruluğu: %48,84
- Sürekli yükseliş baseline: %55,13
- Yükseliş precision: %53,33
- Yükseliş recall: %31,01
- Düşüş recall: %66,67
- Getiri MAE: 7,17 yüzde puan
- Getiri RMSE: 10,37 yüzde puan
- Getiri bias: -1,99 yüzde puan
- Getiri R²: -0,8208
- Yüksek güvenli görünen tahminlerde yön doğruluğu: %42,21 (154 tahmin)

Model, özellikle 2026 Haziran ara döneminde zayıf kaldı ve yükselişleri gereğinden az tahmin etti. Yüksek güven skoru da daha yüksek doğruluk üretmedi; bu nedenle skor işlem güveni olarak kullanılmamalıdır.

## Aynı testte referans kıyası

| Model | Yön doğruluğu | MAE | R² |
|---|---:|---:|---:|
| Katılım v2 | %47,01 | 7,17 | -0,8208 |
| Orijinal Kronos base | %47,44 | 19,88 | -12,5330 |
| Eski hatalı BIST fine-tune (yalnız referans) | %48,29 | 28,38 | -33,9774 |
| Sürekli yükseliş baseline | %55,13 | — | — |

Katılım v2, getiri büyüklüğü hatasını ciddi biçimde azaltmıştır; fakat yön tahmininde hem basit baseline'ın hem de kullanılabilir bir finansal avantaj seviyesinin altındadır.

## Uygulanan güvenlik kararı

- `kronos_predictor.py` yeni `katilim_daily_v2` checkpointlerini yükler.
- Ham skor ve ham beklenen getiri araştırma amaçlı hesaplanıp kaydedilebilir.
- `KRONOS_SIGNALS_ENABLED=false` iken karar motoruna nötr `0.50` skor ve `%0` beklenen getiri aktarılır.
- `TRUST_SCORES_ENABLED=false` kalır.
- Canlı broker işlemleri kod tarafından engellenmiştir; yalnızca simülasyon desteklenir.
- Telegram işlem onay zincirine dahil edilmemiştir.

## Sonraki model için öneri

Bir sonraki eğitimde hedef, ham fiyat tokenı yerine doğrudan beş günlük yön/getiri sınıflandırması olmalıdır. Walk-forward çapraz doğrulama, işlem maliyeti, sınıf dengesi ve kalibrasyon eklenmeden model sinyalleri etkinleştirilmemelidir. Kabul ölçütü en azından ayrılmış dönemlerin çoğunda baseline'ı geçen dengeli yön doğruluğu ve pozitif R² olmalıdır.
