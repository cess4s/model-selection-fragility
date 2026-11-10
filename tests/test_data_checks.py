"""Veri bütünlüğü hata yollarının yapay dosyalarla doğrulaması.

Kapsanan durumlar:
  - Bozuk hash (arşiv, manifest SHA-256'sı ile uyuşmuyor) -> açıklayıcı ValueError;
  - Eksik manifest -> açık hata + çözüm mesajı (hash kontrolü sessizce atlanmaz);
  - Arşiv yok + --download yok -> açıklayıcı hata;
  - Doğru hash -> doğrulama geçer;
  - Tekrarlı istasyon-saat anahtarı -> açıklayıcı ValueError;
  - Eksik saat (zaman ızgarası deliği) -> açıklayıcı ValueError;
  - 12 istasyon CSV kuralı -> açıklayıcı ValueError.

Tüm dosyalar geçici klasörlerde oluşturulur; gerçek ham arşive dokunulmaz.
Çalıştırma (repo kökünden):
  .venv/Scripts/python.exe tests/test_data_checks.py
"""
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import rawdata  # noqa: E402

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


def write_manifest(root: Path, payload: bytes, sha256: str) -> None:
    (root / 'data/raw').mkdir(parents=True, exist_ok=True)
    (root / 'data/raw/manifest.json').write_text(json.dumps({
        'url': rawdata.URL,
        'downloaded_at_utc': '2026-01-01T00:00:00+00:00',
        'sha256': sha256,
        'bytes': len(payload),
        'citation': rawdata.CITATION,
        'license': rawdata.LICENSE,
    }, indent=2) + '\n', encoding='utf-8')


def test_corrupt_archive_hash_gives_explicit_error():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'data/raw').mkdir(parents=True)
        payload = b'bu bozuk bir arsiv'
        (root / 'data/raw/beijing.zip').write_bytes(payload)
        write_manifest(root, payload, sha256=rawdata.digest(b'baska icerik'))
        try:
            rawdata.ensure_archive(root, download=False)
        except ValueError as exc:
            msg = str(exc)
            assert 'SHA-256' in msg, 'hata mesajı hash uyuşmazlığını söylemeli'
            assert '--download' in msg, 'çözüm mesajı indirme yolunu göstermeli'
        else:
            raise AssertionError('bozuk hash için hata bekleniyordu')


def test_missing_manifest_gives_explicit_error():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'data/raw').mkdir(parents=True)
        (root / 'data/raw/beijing.zip').write_bytes(b'x')
        try:
            rawdata.ensure_archive(root, download=False)
        except FileNotFoundError as exc:
            msg = str(exc)
            assert 'manifest.json' in msg
            assert '--download' in msg, 'çözüm mesajı indirme yolunu göstermeli'
            assert 'doğrulanmış kabul edilmez' in msg, 'mevcut arşiv doğrulanmış sayılmamalı'
        else:
            raise AssertionError('eksik manifest için hata bekleniyordu')


def test_archive_missing_without_download():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        try:
            rawdata.ensure_archive(root, download=False)
        except FileNotFoundError as exc:
            assert '--download' in str(exc)
        else:
            raise AssertionError('arşiv yokken hata bekleniyordu')


def test_valid_hash_passes():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'data/raw').mkdir(parents=True)
        payload = b'gecerli arsiv'
        (root / 'data/raw/beijing.zip').write_bytes(payload)
        write_manifest(root, payload, sha256=rawdata.digest(payload))
        assert rawdata.ensure_archive(root, download=False) == payload


FULL_COLS = ['No', 'year', 'month', 'day', 'hour', 'PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3',
             'TEMP', 'PRES', 'DEWP', 'RAIN', 'wd', 'WSPM', 'station']


def hour_frame(station: str, timestamps: list) -> pd.DataFrame:
    rows = []
    for i, ts in enumerate(timestamps):
        rows.append({'No': i, 'year': ts.year, 'month': ts.month, 'day': ts.day, 'hour': ts.hour,
                     'PM2.5': 10.0, 'station': station})
    return pd.DataFrame(rows, columns=FULL_COLS)


def test_duplicate_station_hour_gives_explicit_error():
    ts = [pd.Timestamp('2013-03-01 00:00'), pd.Timestamp('2013-03-01 00:00')]
    frames = [hour_frame('A', ts)]
    try:
        rawdata.validate_and_build_hourly(frames, expected_rows=None, expected_stations=1)
    except ValueError as exc:
        assert 'Tekrarlı' in str(exc), 'hata mesajı tekrarlı anahtarı söylemeli'
    else:
        raise AssertionError('tekrarlı anahtar için hata bekleniyordu')


def test_missing_hour_gives_explicit_error():
    ts = [pd.Timestamp('2013-03-01') + pd.Timedelta(hours=h)
          for h in list(range(5)) + list(range(6, 24))]
    frames = [hour_frame('A', ts)]
    try:
        rawdata.validate_and_build_hourly(frames, expected_rows=None, expected_stations=1)
    except ValueError as exc:
        msg = str(exc)
        assert 'Eksik zaman damgaları' in msg
        assert "'A': 1" in msg, 'hata mesajı istasyonu ve eksik saat sayısını söylemeli'
    else:
        raise AssertionError('eksik saat için hata bekleniyordu')


def test_twelve_station_csv_rule():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        for s in ['A', 'B', 'C']:
            z.writestr(f'PRSA_Data_{s}_x.csv', 'a,b\n1,2\n')
    try:
        rawdata.read_station_frames(buf.getvalue())
    except ValueError as exc:
        assert '12 istasyon' in str(exc)
    else:
        raise AssertionError('3 CSV için hata bekleniyordu')


def main():
    check('bozuk hash -> açıklayıcı hata', test_corrupt_archive_hash_gives_explicit_error)
    check('eksik manifest -> açık hata + çözüm', test_missing_manifest_gives_explicit_error)
    check('arşiv yok + --download yok -> hata', test_archive_missing_without_download)
    check('doğru hash -> doğrulama geçer', test_valid_hash_passes)
    check('tekrarlı istasyon-saat -> hata', test_duplicate_station_hour_gives_explicit_error)
    check('eksik saat -> hata', test_missing_hour_gives_explicit_error)
    check('12 istasyon CSV kuralı -> hata', test_twelve_station_csv_rule)
    failed = [c for c in CHECKS if not c[1]]
    for name, ok, msg in CHECKS:
        print(f'{"PASS" if ok else "FAIL"}  {name}' + (f'  -> {msg}' if msg else ''))
    print(f'{len(CHECKS) - len(failed)}/{len(CHECKS)} kontrol geçti')
    if failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
