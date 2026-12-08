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
  .venv/Scripts/python.exe -m unittest tests/test_data_checks.py -v
"""
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import rawdata  # noqa: E402

FULL_COLS = ['No', 'year', 'month', 'day', 'hour', 'PM2.5', 'PM10', 'SO2', 'NO2', 'CO', 'O3',
             'TEMP', 'PRES', 'DEWP', 'RAIN', 'wd', 'WSPM', 'station']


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


def hour_frame(station: str, timestamps: list) -> pd.DataFrame:
    rows = []
    for i, ts in enumerate(timestamps):
        rows.append({'No': i, 'year': ts.year, 'month': ts.month, 'day': ts.day, 'hour': ts.hour,
                     'PM2.5': 10.0, 'station': station})
    return pd.DataFrame(rows, columns=FULL_COLS)


class DataIntegrityCheckTests(unittest.TestCase):
    def test_corrupt_archive_hash_gives_explicit_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'data/raw').mkdir(parents=True)
            payload = b'bu bozuk bir arsiv'
            (root / 'data/raw/beijing.zip').write_bytes(payload)
            write_manifest(root, payload, sha256=rawdata.digest(b'baska icerik'))
            with self.assertRaises(ValueError) as ctx:
                rawdata.ensure_archive(root, download=False)
            msg = str(ctx.exception)
            self.assertIn('SHA-256', msg)
            self.assertIn('--download', msg)

    def test_missing_manifest_gives_explicit_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'data/raw').mkdir(parents=True)
            (root / 'data/raw/beijing.zip').write_bytes(b'x')
            with self.assertRaises(FileNotFoundError) as ctx:
                rawdata.ensure_archive(root, download=False)
            msg = str(ctx.exception)
            self.assertIn('manifest.json', msg)
            self.assertIn('--download', msg)
            self.assertIn('doğrulanmış kabul edilmez', msg)

    def test_archive_missing_without_download(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(FileNotFoundError) as ctx:
                rawdata.ensure_archive(root, download=False)
            self.assertIn('--download', str(ctx.exception))

    def test_valid_hash_passes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'data/raw').mkdir(parents=True)
            payload = b'gecerli arsiv'
            (root / 'data/raw/beijing.zip').write_bytes(payload)
            write_manifest(root, payload, sha256=rawdata.digest(payload))
            self.assertEqual(rawdata.ensure_archive(root, download=False), payload)

    def test_duplicate_station_hour_gives_explicit_error(self):
        ts = [pd.Timestamp('2013-03-01 00:00'), pd.Timestamp('2013-03-01 00:00')]
        frames = [hour_frame('A', ts)]
        with self.assertRaises(ValueError) as ctx:
            rawdata.validate_and_build_hourly(frames, expected_rows=None, expected_stations=1)
        self.assertIn('Tekrarlı', str(ctx.exception))

    def test_missing_hour_gives_explicit_error(self):
        ts = [pd.Timestamp('2013-03-01') + pd.Timedelta(hours=h)
              for h in list(range(5)) + list(range(6, 24))]
        frames = [hour_frame('A', ts)]
        with self.assertRaises(ValueError) as ctx:
            rawdata.validate_and_build_hourly(frames, expected_rows=None, expected_stations=1)
        msg = str(ctx.exception)
        self.assertIn('Eksik zaman damgaları', msg)
        self.assertIn("'A': 1", msg)

    def test_twelve_station_csv_rule(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, 'w') as z:
            for s in ['A', 'B', 'C']:
                z.writestr(f'PRSA_Data_{s}_x.csv', 'a,b\n1,2\n')
        with self.assertRaises(ValueError) as ctx:
            rawdata.read_station_frames(buf.getvalue())
        self.assertIn('12 istasyon', str(ctx.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
