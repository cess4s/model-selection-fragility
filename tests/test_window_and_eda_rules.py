"""Pencere kapsaması, ısınma dönemi sınırı, ortak örneklem tanımı ve dönem ayrımı testleri.

Kapsanan senaryolar (Yahya görev 2, 3, 4 ve 6):
  1. 1 Mart'tan başlayan 30 günlük küçük örnekte ısınma dönemi sınırının
     (FIRST_EVAL_FEATURE_DATE = 2013-03-28, ilk hedef = 2013-03-29 vs alternatif
     ilk 28 özellik günü dışlanırsa d >= 2013-03-29, hedef >= 2013-03-30) elle
     hesaplanan sonuçlarla birebir uyuşması;
  2. Başlangıcı eksik seri, uzun kesinti, iki istasyon ve 7/14/28 günlük pencereler
     içeren sentetik veride:
     - tam gözlenen pencere (complete_observed_pm25_window_*),
     - en az bir gözlem içeren pencere (at_least_1_observed_pm25_in_window_*),
     - geçmişten PM2.5 ileri taşınabilen gün (pm25_ffill_available_after_warmup)
     sayılarının elle hesaplanan değerlerle eşleşmesi ve koşullarının ayrışması;
  3. Kesintisiz günlük takvim ve istasyon sırası doğrulaması:
     - eksik takvim günü (tarih ızgarası deliği) veya tekrarlı (station, date)
       durumunda açık ValueError alınması,
     - karışık sıradaki girişin istasyon ve tarih sırasına sokularak istasyonlar
       arası pencere/ffill sızıntısını önlemesi;
  4. Korelasyon ve aylık rejim tablolarında dönem kapsamı (tüm dönem vs geliştirme
     dönemi) ve geçerli çift sayılarının görünür olması.

Gerçek ham arşive dokunmaz. Çalıştırma (repo kökünden):
  .venv/Scripts/python.exe tests/test_window_and_eda_rules.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import stage5  # noqa: E402

CHECKS = []


def check(name, fn):
    try:
        fn()
    except AssertionError as exc:
        CHECKS.append((name, False, str(exc)))
    except Exception as exc:
        CHECKS.append((name, False, f'{type(exc).__name__}: {exc}'))
    else:
        CHECKS.append((name, True, ''))


def make_daily_station(station: str, start_date: str, num_days: int, missing_day_indices=(), split='train') -> pd.DataFrame:
    """1-tabanlı gün indekslerine (1..num_days) göre günlük istasyon serisi kurar."""
    dates = pd.date_range(start_date, periods=num_days, freq='D')
    pm25 = [np.nan if (i + 1) in missing_day_indices else float(10 + i) for i in range(num_days)]
    hours = [10 if (i + 1) in missing_day_indices else 24 for i in range(num_days)]
    df = pd.DataFrame({
        'station': station,
        'date': dates,
        'pm25_mean': pm25,
        'pm25_hours': hours,
    })
    df['target_date'] = df['date'] + pd.Timedelta(days=1)
    target_map = df.set_index('date')['pm25_mean']
    df['target_pm25_next_day'] = df['target_date'].map(target_map)
    df['split'] = split
    for idx_col, col in enumerate(['temp_mean', 'pres_mean', 'dewp_mean', 'rain_sum', 'wspm_mean',
                                   'pm10_mean', 'so2_mean', 'no2_mean', 'co_mean', 'o3_mean']):
        df[col] = [float(20 + idx_col + (i * 0.5)) for i in range(num_days)]
    return df


def test_warmup_boundary_30d_march_example():
    """Görev 2.3: 1 Mart'tan başlayan 30 günlük (01..30 Mart) eksiksiz örnekte elle doğrulama.

    - Gün 30 (30 Mart) ertesi günü (31 Mart) örnek dışında olduğundan geçerli hedef üretmez.
    - Geçerli hedefler d = 01..29 Mart (toplam 29 gün) için mevcuttur.
    - Yorum A (benimsenen, gün d dahil 28 günlük pencere, d >= 2013-03-28):
      İlk 27 özellik günü (01..27 Mart) ısınma olarak dışlanır.
      İlk geçerli özellik günü d = 2013-03-28 (pencere 01..28 Mart = 28 gün),
      ilk geçerli hedef günü target_date = 2013-03-29.
      Değerlendirilen özellik günleri: 28 Mart ve 29 Mart -> tam 2 gün.
    - Yorum B (ilk 28 özellik günü 01..28 Mart dışlanırsa, d >= 2013-03-29):
      İlk geçerli özellik günü d = 2013-03-29, ilk geçerli hedef günü = 2013-03-30 -> tam 1 gün.
    """
    daily = make_daily_station('S1', '2013-03-01', 30, missing_day_indices=())
    cov = stage5.compute_window_coverage(daily)

    assert cov['warmup_policy']['first_evaluated_feature_date'] == '2013-03-28'
    assert cov['warmup_policy']['first_evaluated_target_date'] == '2013-03-29'
    assert cov['window_28d']['complete_observed_pm25_window_all_dates'] == 2
    assert cov['window_28d']['complete_observed_pm25_window_after_warmup'] == 2
    assert cov['pm25_ffill_available_after_warmup'] == 2
    assert cov['pm25_ffill_available_if_first_28_feature_days_excluded_from_2013_03_29'] == 1


def test_two_stations_initial_missing_and_long_gap_window_counts():
    """Görev 3.2 ve 6.1: Başlangıcı eksik seri, uzun kesinti ve iki istasyonda 7/14/28g pencereler.

    1 Mart'tan başlayan 35 günlük (d = gün 1..35, 01.03.2013..04.04.2013) iki istasyon:
    İsnma sonrası değerlendirme aralığı: d >= 2013-03-28 (gün 28..34; gün 35'in ertesi günü
    tablo dışında olduğundan hedefi NaN'dir -> aday günler: 28, 29, 30, 31, 32, 33, 34 = 7 gün/istasyon).

    - İstasyon A (başlangıcı tamamen eksik seri + 29. günde ilk gözlem):
      pm25_mean gün 1..28 boyunca NaN (28 günlük kesinti), gün 29..35 boyunca geçerli.
      Isınma sonrası aday günler (28..34) için:
      * Hedef (d+1): d=28 için hedef gün 29 (geçerli), ..., d=34 için hedef gün 35 (geçerli) -> 7 geçerli hedef.
      * ffill(PM2.5): d=28'de geçmişte hiç gözlem olmadığı için ffill NaN! d=29..34'te geçerli -> 6 gün.
      * En az 1 gözlem:
        - W=7, 14, 28 için d=28'de pencere tamamen NaN (cnt_any=0), d=29..34'te cnt_any>=1 -> 6 gün.
      * Tam gözlenen pencere (cnt_all == W):
        - W=1: d=28 NaN, d=29..34 geçerli -> 6 gün.
        - W=7: d=34'te bile pencere [28..34] içinde gün 28 NaN (yalnız 6 geçerli gün var) -> 0 gün.
        - W=14: 0 gün.
        - W=28: 0 gün.

    - İstasyon B (orta kısımda uzun kesinti: gün 15..22 arası 8 gün eksik):
      pm25_mean gün 1..14 geçerli, gün 15..22 NaN (8 gün kesinti), gün 23..35 geçerli.
      Isınma sonrası aday günler (28..34) için:
      * Hedef (d+1): gün 29..35 tamamı geçerli -> 7 geçerli hedef.
      * ffill(PM2.5): gün 1'den itibaren geçerli olduğundan d=28..34 tamamında ffill mevcut -> 7 gün.
      * En az 1 gözlem (W=7, 14, 28): d=28..34 tamamında en az 1 geçerli gün var -> 7 gün.
      * Tam gözlenen pencere (cnt_all == W):
        - W=1: d=28..34 tamamı geçerli -> 7 gün.
        - W=7:
          d=28 penceresi [22..28] -> gün 22 NaN (6 geçerli) -> eksik!
          d=29..34 pencereleri [23..29]..[28..34] -> tamamı geçerli -> 6 gün.
        - W=14:
          d=28..34 için 14 günlük pencere en geç [21..34] aralığını kapsar ve gün 21..22 NaN içerir -> 0 gün.
        - W=28:
          d=28..34 için 28 günlük pencere gün 15..22 kesintisini içerir -> 0 gün.

    Toplam (İstasyon A + İstasyon B, ısınma sonrası d >= 28):
      - pm25_ffill_available_after_warmup = 6 (A) + 7 (B) = 13
      - W=1 tam pencere = 6 (A) + 7 (B) = 13
      - W=7 tam pencere = 0 (A) + 6 (B) = 6; en az 1 gözlem = 6 (A) + 7 (B) = 13
      - W=14 tam pencere = 0 (A) + 0 (B) = 0; en az 1 gözlem = 6 (A) + 7 (B) = 13
      - W=28 tam pencere = 0 (A) + 0 (B) = 0; en az 1 gözlem = 6 (A) + 7 (B) = 13
    """
    st_a = make_daily_station('A', '2013-03-01', 35, missing_day_indices=range(1, 29))
    st_b = make_daily_station('B', '2013-03-01', 35, missing_day_indices=range(15, 23))
    # İstasyon ve tarih sırasını kasten karıştırarak sıralama doğrulamasını da sına
    combined = pd.concat([st_b, st_a], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    cov = stage5.compute_window_coverage(combined)
    assert cov['calendar_continuity_verified'] is True
    assert cov['pm25_ffill_available_after_warmup'] == 13
    assert cov['window_1d']['complete_observed_pm25_window_after_warmup'] == 13
    assert cov['window_7d']['complete_observed_pm25_window_after_warmup'] == 6
    assert cov['window_7d']['at_least_1_observed_pm25_in_window_after_warmup'] == 13
    assert cov['window_14d']['complete_observed_pm25_window_after_warmup'] == 0
    assert cov['window_14d']['at_least_1_observed_pm25_in_window_after_warmup'] == 13
    assert cov['window_28d']['complete_observed_pm25_window_after_warmup'] == 0
    assert cov['window_28d']['at_least_1_observed_pm25_in_window_after_warmup'] == 13


def test_calendar_gap_and_duplicate_rejected():
    """Görev 3.3: Kesintisiz günlük takvim doğrulaması eksik gün veya tekrarlı tarihte hata vermeli."""
    daily = make_daily_station('A', '2013-03-01', 30)
    # 10. günü silerek takvim deliği oluştur
    gapped = daily.drop(index=9).reset_index(drop=True)
    try:
        stage5.compute_window_coverage(gapped)
    except ValueError as exc:
        assert 'kesintisiz değil' in str(exc)
    else:
        raise AssertionError('eksik takvim gününde ValueError bekleniyordu')

    # Tekrarlı (station, date) oluştur
    dup = pd.concat([daily, daily.iloc[[0]]], ignore_index=True)
    try:
        stage5.compute_window_coverage(dup)
    except ValueError as exc:
        assert 'tekrarlı' in str(exc)
    else:
        raise AssertionError('tekrarlı (station, date) için ValueError bekleniyordu')


def test_period_scope_and_pair_counts_in_eda_tables():
    """Görev 4: Korelasyon ve aylık rejim tablolarında dönem etiketi ve çift sayıları kontrolü."""
    st_dev = make_daily_station('A', '2016-08-01', 10, split='validation')
    st_test = make_daily_station('A', '2016-09-01', 10, split='test')
    daily = pd.concat([st_dev, st_test], ignore_index=True)

    corr_df = stage5.compute_correlations_table(daily)
    required_cols = {
        'period_scope', 'aggregation_scope',
        'n_pairs_same_day_d', 'n_pairs_next_day',
        'dev_n_pairs_same_day_d', 'dev_n_pairs_next_day',
        'dev_pearson_target_d_plus_1', 'dev_spearman_target_d_plus_1',
    }
    assert required_cols.issubset(set(corr_df.columns)), f'Eksik kolonlar: {required_cols - set(corr_df.columns)}'
    lag0 = corr_df[corr_df['feature'] == 'pm25_mean (lag 0, gun d)'].iloc[0]
    assert lag0['n_pairs_next_day'] == 18
    assert lag0['dev_n_pairs_next_day'] == 9

    monthly_df = stage5.compute_monthly_regime_table(daily)
    assert 'period_scope' in monthly_df.columns
    aug = monthly_df[monthly_df['target_year_month'] == '2016-08'].iloc[0]
    sep = monthly_df[monthly_df['target_year_month'] == '2016-09'].iloc[0]
    assert aug['period_scope'] == 'development_period'
    assert sep['period_scope'] == 'test_period'
    assert sep['protocol_phase'] == 'test_6m_target_inspected_no_model_eval'


def main():
    check('30 günlük Mart örneğinde ısınma sınırı (28 Mart özellik / 29 Mart hedef)', test_warmup_boundary_30d_march_example)
    check('başlangıcı eksik seri + uzun kesinti + 2 istasyon 7/14/28g pencere sayıları', test_two_stations_initial_missing_and_long_gap_window_counts)
    check('kesintisiz günlük takvim ve tekrarlı tarih kontrolü', test_calendar_gap_and_duplicate_rejected)
    check('EDA tablolarında dönem ayrımı ve geçerli çift sayıları', test_period_scope_and_pair_counts_in_eda_tables)
    failed = [c for c in CHECKS if not c[1]]
    for name, ok, msg in CHECKS:
        print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  -> {msg}' if msg else ''))
    print(f'{len(CHECKS) - len(failed)}/{len(CHECKS)} kontrol geçti')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
