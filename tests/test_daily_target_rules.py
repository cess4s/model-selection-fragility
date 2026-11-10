"""Günlük hedef kurallarının küçük yapay veriyle doğrulaması.

Kapsanan kurallar (src/rawdata.py build_daily_targets):
  - 17 geçerli saat -> gün ortalaması geçersiz (NaN), hedef üretilmez;
  - 18 geçerli saat -> ortalama hesaplanır ve hedef tam ertesi günle eşleşir;
  - Eksik ertesi gün başka bir günle eşleştirilmez (hedef doldurulmaz);
  - İstasyonlar birbirine karışmaz.

Gerçek ham arşive dokunmaz. Çalıştırma (repo kökünden):
  .venv/Scripts/python.exe tests/test_daily_target_rules.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from rawdata import build_daily_targets  # noqa: E402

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


def make_day(station, date_str, pm25_by_hour):
    """pm25_by_hour: {saat: deger}. Yalnız listelenen saatler satır üretir."""
    rows = [
        {'station': station, 'date': pd.Timestamp(date_str), 'PM2.5': value}
        for hour, value in sorted(pm25_by_hour.items())
    ]
    return pd.DataFrame(rows)


def test_17_hours_invalid():
    daily = build_daily_targets(make_day('A', '2013-03-01', {h: 10.0 for h in range(17)}))
    row = daily.iloc[0]
    assert row['pm25_hours'] == 17
    assert pd.isna(row['pm25_mean']), '17 saatlik günün ortalaması NaN olmalı'
    assert pd.isna(row['target_pm25_next_day']), 'geçersiz gün hedef üretmemeli'


def test_18_hours_valid_and_exact_next_day():
    day1 = make_day('A', '2013-03-01', {h: 10.0 for h in range(18)})
    day2 = make_day('A', '2013-03-02', {h: 20.0 for h in range(24)})
    daily = build_daily_targets(pd.concat([day1, day2], ignore_index=True))
    row = daily[(daily['station'] == 'A') & (daily['date'] == pd.Timestamp('2013-03-01'))].iloc[0]
    assert row['pm25_hours'] == 18
    assert row['pm25_mean'] == 10.0
    assert row['target_date'] == pd.Timestamp('2013-03-02'), 'hedef takvimde tam ertesi gün olmalı'
    assert row['target_pm25_next_day'] == 20.0, 'hedef ertesi günün ortalaması olmalı'


def test_missing_next_day_not_matched_to_other_days():
    # d geçerli (18 saat); d+1 geçersiz (2 saat); d+2 geçerli (18 saat).
    # d'nin hedefi d+2'nin değerini almamalı; doldurulmamalı.
    parts = [
        make_day('A', '2013-03-01', {h: 10.0 for h in range(18)}),
        make_day('A', '2013-03-02', {h: 10.0 for h in range(2)}),
        make_day('A', '2013-03-03', {h: 30.0 for h in range(18)}),
    ]
    daily = build_daily_targets(pd.concat(parts, ignore_index=True))
    assert len(daily) == 3
    # d'nin ertesi günü (d+1) geçersiz: hedefi d+2'nin değeriyle doldurulmamalı.
    row = daily[daily['date'] == pd.Timestamp('2013-03-01')].iloc[0]
    assert pd.isna(row['target_pm25_next_day']), 'd hedefi NaN kalmalı (d+2 ile eşleşmemeli)'
    # d+1 kendi ertesi gününe (d+2) bakabilir; bu hedef meşrudur ve korunmalı.
    row2 = daily[daily['date'] == pd.Timestamp('2013-03-02')].iloc[0]
    assert pd.isna(row2['pm25_mean']), '2 saatlik günün ortalaması geçersiz olmalı'
    assert row2['target_pm25_next_day'] == 30.0, 'd+1 kendi ertesi günüyle eşleşmeli'
    assert daily['target_pm25_next_day'].notna().sum() == 1


def test_stations_do_not_mix():
    # A(d) geçerli (50), A(d+1) geçersiz (1 saat); B(d+1) geçerli (90).
    # A(d) hedefi B'nin d+1 değerini almamalı.
    parts = [
        make_day('A', '2013-03-01', {h: 50.0 for h in range(18)}),
        make_day('A', '2013-03-02', {h: 50.0 for h in range(1)}),
        make_day('B', '2013-03-02', {h: 90.0 for h in range(18)}),
    ]
    daily = build_daily_targets(pd.concat(parts, ignore_index=True))
    a = daily[(daily['station'] == 'A') & (daily['date'] == pd.Timestamp('2013-03-01'))].iloc[0]
    assert pd.isna(a['target_pm25_next_day']), 'A(d) hedefi B istasyonunun değerini almamalı'
    b = daily[(daily['station'] == 'B') & (daily['date'] == pd.Timestamp('2013-03-02'))].iloc[0]
    assert b['pm25_mean'] == 90.0


def main():
    check('17 saat geçersiz', test_17_hours_invalid)
    check('18 saat geçerli + tam ertesi gün eşleşmesi', test_18_hours_valid_and_exact_next_day)
    check('eksik ertesi gün başka günle eşleşmez', test_missing_next_day_not_matched_to_other_days)
    check('istasyonlar birbirine karışmaz', test_stations_do_not_mix)
    failed = [c for c in CHECKS if not c[1]]
    for name, ok, msg in CHECKS:
        print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  -> {msg}' if msg else ''))
    print(f'{len(CHECKS) - len(failed)}/{len(CHECKS)} kontrol geçti')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
