# Smart Feedback Analyzer — Qiymətləndirmə Hesabatı

- **Tarix (UTC):** 2026-12-08T12:25:05.780730+00:00
- **Test dəsti:** `data/test_reviews.csv` (66 rəy: {'Positive': 22, 'Neutral': 22, 'Negative': 22}, 12 sarkastik, 11 qarışıq, 8 mövzusuz)
- **Model:** `gemini-4-hydrogen`

## 1. Ümumi Müqayisə (LLM vs Keyword Baseline vs Ablation)

| Sistem | Status | Ton Dəqiqliyi | Macro-F1 | Mövzu Macro-F1 | Sarkastik Alt-dəst Dəqiqliyi |
|---|---|---:|---:|---:|---:|
| Keyword Rules Baseline | completed | 62.1% | 0.6069 | 0.9588 | 0.0% |
| LLM (Sarkazm təlimatı OLMADAN — Ablation) | not_run_missing_api_key | N/A (API açarı tələb olunur) | N/A | N/A | N/A |
| LLM (Sarkazm təlimatı İLƏ — Tam sistem) | not_run_missing_api_key | N/A (API açarı tələb olunur) | N/A | N/A | N/A |

> **Qeyd:** Real `GEMINI_API_KEY` mühitdə təyin olunmadığı üçün LLM və sarkazm ablasiya nəticələri hələ icra edilməyib. Uydurma rəqəmlər əlavə edilməyib. `.env` faylına `GEMINI_API_KEY` əlavə edib `python evaluate.py` işə saldıqda bu cədvəl real nəticələrlə yenilənəcək.

## 2. Keyword Rules Baseline — Detallı Nəticələr

### Sinif üzrə Ton Metrikaları

| Sinif | Precision | Recall | F1 | Dəstək (Support) |
|---|---:|---:|---:|---:|
| Positive | 0.6923 | 0.8182 | 0.7500 | 22 |
| Neutral | 0.5357 | 0.6818 | 0.6000 | 22 |
| Negative | 0.6667 | 0.3636 | 0.4706 | 22 |

### Qarışıqlıq Matrisi (Confusion Matrix: Sətir = Real, Sütun = Proqnoz)

| Real \ Proqnoz | Positive | Neutral | Negative | ERROR |
|---|---:|---:|---:|---:|
| Positive | 18 | 4 | 0 | 0 |
| Neutral | 3 | 15 | 4 | 0 |
| Negative | 5 | 9 | 8 | 0 |

### Mövzu üzrə Multi-label Metrikalar

Dəqiq mövzu dəsti uyğunluğu (Exact Match): 87.9%

| Mövzu | Precision | Recall | F1 | Dəstək |
|---|---:|---:|---:|---:|
| qiymət | 1.0000 | 1.0000 | 1.0000 | 20 |
| xidmət | 0.9474 | 1.0000 | 0.9730 | 18 |
| keyfiyyət | 1.0000 | 0.9167 | 0.9565 | 24 |
| çatdırılma | 0.8571 | 0.9600 | 0.9057 | 25 |

### Səhv Təsnif Edilmiş Nümunələr

Cəmi 33 nümunədə ton və ya mövzu uyğunsuzluğu aşkarlandı (ilk 25 göstərilir):

| ID | Rəy | Real Ton / Mövzular | Proqnoz Ton / Mövzular | Sarkazm |
|---:|---|---|---|---|
| 6 | Sifariş verdiyim gün çatdırdılar, satıcı da çox diqqətli idi. | Positive / çatdırılma, xidmət | Neutral / xidmət, çatdırılma | Xeyr |
| 9 | Qiyməti büdcəyə uyğundur, servis heyəti də seçimdə çox kömək etdi. | Positive / qiymət, xidmət | Neutral / qiymət, xidmət | Xeyr |
| 12 | Keyfiyeti bombadi, catdirilma da suretli idi, razi qaldim. | Positive / keyfiyyət, çatdırılma | Neutral / keyfiyyət, çatdırılma | Xeyr |
| 16 | Great product quality and fair price, arrived right on time. | Positive / keyfiyyət, qiymət, çatdırılma | Positive / qiymət, keyfiyyət | Xeyr |
| 17 | Kuryer çox nəzakətli idi, üstəlik qiymət də bazarla müqayisədə ucuzdur. | Positive / çatdırılma, qiymət | Positive / qiymət, xidmət, çatdırılma | Xeyr |
| 18 | Dikişləri və parçası əla vəziyyətdədir, yuyulandan sonra da korlanmadı. | Positive / keyfiyyət | Neutral / keyfiyyət | Xeyr |
| 21 | Əla təcrübə oldu, yenidən buradan sifariş edəcəyəm. | Positive / — | Positive / çatdırılma | Xeyr |
| 23 | Çatdırılma çox gecikdi, amma məhsul keyfiyyətlidir. | Neutral / çatdırılma, keyfiyyət | Negative / keyfiyyət, çatdırılma | Xeyr |
| 25 | Xidmət səviyyəsi yaxşı idi, amma kuryer 2 gün gec gəldi. | Neutral / xidmət, çatdırılma | Positive / xidmət, çatdırılma | Xeyr |
| 26 | Məhsul keyfiyyətcə normaldır, amma bu qiymətə daha yaxşısını gözləyirdim. | Neutral / keyfiyyət, qiymət | Positive / qiymət, keyfiyyət | Xeyr |
| 30 | Servis əladır, amma qiymətlər son vaxtlar xeyli qalxıb. | Neutral / xidmət, qiymət | Positive / qiymət, xidmət | Xeyr |
| 31 | Keyfiyeti pis deyil, sadece catdirilma bir az uzandi, idare eder. | Neutral / keyfiyyət, çatdırılma | Negative / keyfiyyət, çatdırılma | Xeyr |
| 32 | Доставка вовремя, но цена немного завышена. | Neutral / çatdırılma, qiymət | Negative / qiymət, çatdırılma | Xeyr |
| 33 | Sifarişi dünən rəsmiləşdirdim, hazırda gözləmə mərhələsindədir. | Neutral / — | Neutral / çatdırılma | Xeyr |
| 37 | Qiymət bazar ortalamasındadır, nə baha, nə də ucuz. | Neutral / qiymət | Negative / qiymət | Xeyr |
| 39 | İlk dəfədir sifariş edirəm, hələ tam fikir formalaşmayıb. | Neutral / — | Neutral / çatdırılma | Xeyr |
| 40 | Norm mehsuldu, ne super ne pis, adi gunluk istifade ucun gedir. | Neutral / keyfiyyət | Neutral / — | Xeyr |
| 41 | Qablaşdırma sadə idi, məhsul da adi mağazalardakı kimidir. | Neutral / çatdırılma, keyfiyyət | Neutral / çatdırılma | Xeyr |
| 45 | Əla, sifarişim cəmi 3 həftəyə gəldi, bu sürət rekorddur! | Negative / çatdırılma | Positive / çatdırılma | Bəli |
| 46 | Bravo, operator sualıma cavab vermək əvəzinə telefonu üzümə qapatdı, əsl peşəkarlıq! | Negative / xidmət | Neutral / xidmət | Bəli |
| 47 | Super qiymətdir vallah, bazar qiymətindən cəmi iki dəfə baha satırsınız, halal olsun. | Negative / qiymət | Neutral / qiymət | Bəli |
| 48 | Möhtəşəm keyfiyyətdir, ilk günündəcə cırılıb əlimdə qaldı, təşəkkürlər! | Negative / keyfiyyət | Neutral / keyfiyyət | Bəli |
| 49 | Çox sağ olun, 1 saat əvəzinə cəmi 2 günə gətirdiniz, tələsməyə ehtiyac yox idi. | Negative / çatdırılma | Positive / çatdırılma | Bəli |
| 50 | Müştəri xidmətinizə heyran qaldım, 4 gündür yazdığım mesaja hələ də cavab yoxdur. | Negative / xidmət | Neutral / xidmət | Bəli |
| 51 | Əla endirim eləmisiniz, dünən 50 manat olan malı bu gün 65-ə 'endirmisiniz'. | Negative / qiymət | Positive / qiymət | Bəli |

## 3. LLM (Sarkazm təlimatı OLMADAN) — Detallı Nəticələr

Status: `not_run_missing_api_key` — icra edilməyib.

## 4. LLM (Sarkazm təlimatı İLƏ) — Detallı Nəticələr

Status: `not_run_missing_api_key` — icra edilməyib.
