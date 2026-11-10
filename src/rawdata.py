"""Ortak ham veri okuma ve doğrulama modülü (Aşama 4 ve Aşama 5'in tek kural kaynağı).

İki aşamanın ayrı ayrı kopyaladığı indirme, SHA-256 doğrulama, istasyon CSV
okuma ve saatlik veri kontrollerini tek noktada toplar. Amaç: aynı ham veriyi
aynı kurallarla işlemek ve kuralların zamanla farklılaşmasını önlemek.

Ortak kurallar (her iki aşamada da aynı kodla uygulanır):
  1. Arşiv SHA-256'sı manifest ile doğrulanır; manifest yoksa sessizce
     atlanmaz, açık hata ve çözüm mesajı verilir.
  2. Arşivde tam 12 istasyon CSV'si beklenir.
  3. Birleştirilen veride 420.768 satır beklenir.
  4. Tekrarlı (station, timestamp) anahtarı yasaktır.
  5. İstasyon başına eksik zaman damgası (saatlik ızgara deliği) yasaktır.
  6. Günlük PM2.5 ortalaması en az 18 geçerli saat varsa hesaplanır; hedef
     aynı istasyonun takvimde tam ertesi günüyle eşleştirilir ve eksik hedef
     doldurulmaz; örnek bölme hedef tarihine göre yapılır.
"""
import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

URL = 'https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip'
EXPECTED_ROWS = 420768
EXPECTED_STATIONS = 12
MIN_PM25_HOURS = 18
CITATION = 'Chen, S. (2017). Beijing Multi-Site Air Quality. UCI. DOI: 10.24432/C5RK5G.'
LICENSE = 'CC BY 4.0'


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_output_dirs(root: Path) -> None:
    """İndirme ve çıktı klasörlerini gerektiğinde oluşturur."""
    for rel in ('data/raw', 'data/processed', 'reports/stage4', 'reports/stage5'):
        (root / rel).mkdir(parents=True, exist_ok=True)


def load_manifest(root: Path) -> dict:
    """manifest.json'u okur; yoksa açık hata ve çözüm mesajı verir.

    Manifest olmadan arşiv SHA-256 doğrulaması yapılamaz; bu durumda mevcut
    arşiv doğrulanmış kabul edilmez.
    """
    manifest_path = root / 'data/raw/manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(
            'data/raw/manifest.json bulunamadı: arşivin SHA-256 doğrulaması yapılamıyor, '
            'mevcut data/raw/beijing.zip doğrulanmış kabul edilmez. '
            "Çözüm: arşivi silip repo kökünde 'python src/stage4.py --download' komutuyla "
            'yeniden indirin (manifest yeniden oluşturulur) veya manifest.json dosyasını '
            'yedekten geri yükleyin.'
        )
    return json.loads(manifest_path.read_text(encoding='utf-8'))


def ensure_archive(root: Path, download: bool = False) -> bytes:
    """Arşivi hazırlar ve SHA-256 doğrulamasından geçmiş baytlarını döner.

    Arşiv yoksa --download bayrağı ile indirilir, CRC kontrolünden geçirilir ve
    manifest yazılır; arşiv varsa manifest kaydındaki SHA-256 ile karşılaştırılır.
    Manifest eksikse hash kontrolü sessizce atlanmaz; açık hata verilir.
    """
    archive_path = root / 'data/raw/beijing.zip'
    if not archive_path.exists():
        if not download:
            raise FileNotFoundError(
                'data/raw/beijing.zip bulunamadı; önce repo kökünde '
                "'python src/stage4.py --download' komutunu çalıştırın."
            )
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            if archive.testzip() is not None:
                raise ValueError(
                    'İndirilen arşiv CRC kontrolünden geçemedi (bozuk indirme); tekrar indirin.'
                )
        archive_path.write_bytes(payload)
        (root / 'data/raw/manifest.json').write_text(
            json.dumps({
                'url': URL,
                'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
                'sha256': digest(payload),
                'bytes': len(payload),
                'citation': CITATION,
                'license': LICENSE,
            }, indent=2) + '\n',
            encoding='utf-8',
        )
    payload = archive_path.read_bytes()
    manifest = load_manifest(root)
    if digest(payload) != manifest['sha256']:
        raise ValueError(
            'Ham arşiv, manifest kaydındaki SHA-256 ile eşleşmiyor (dosya değiştirilmiş '
            'ya da bozulmuş). Çözüm: data/raw/beijing.zip dosyasını silip repo kökünde '
            "'python src/stage4.py --download' komutuyla yeniden indirin."
        )
    return payload


def read_station_frames(payload: bytes) -> tuple:
    """Arşivden 12 istasyon CSV'sini okur; (frames, inventory) döner."""
    with zipfile.ZipFile(io.BytesIO(payload)) as outer:
        nested = [n for n in outer.namelist() if n.endswith('.zip')]
        if len(nested) > 1:
            raise ValueError(f'Arşivde birden fazla iç .zip dosyası var: {nested}')
        inner_payload = outer.read(nested[0]) if len(nested) == 1 else payload
    frames, inventory = [], []
    with zipfile.ZipFile(io.BytesIO(inner_payload)) as archive:
        names = sorted(
            n for n in archive.namelist()
            if Path(n).name.startswith('PRSA_Data_') and n.endswith('.csv')
        )
        if len(names) != EXPECTED_STATIONS:
            raise ValueError(
                f'{EXPECTED_STATIONS} istasyon CSV dosyası bekleniyordu, {len(names)} bulundu'
            )
        for name in names:
            content = archive.read(name)
            frame = pd.read_csv(io.BytesIO(content), na_values=['NA'])
            frames.append(frame)
            inventory.append({'file': name, 'rows': len(frame), 'sha256': digest(content)})
    return frames, inventory


def validate_and_build_hourly(
    frames: list,
    expected_rows: int = EXPECTED_ROWS,
    expected_stations: int = EXPECTED_STATIONS,
) -> tuple:
    """İstasyon çerçevelerini birleştirir ve ortak saatlik veri kontrollerini uygular.

    Kontroller: tekrarlı istasyon-saat anahtarı, beklenen satır sayısı, beklenen
    istasyon sayısı ve istasyon başına eksik zaman damgası. Her iki aşama aynı
    kuralları bu fonksiyondan alır. (expected_rows/expected_stations parametreleri
    sentetik test verileri içindir; üretimde varsayılanlar kullanılır.)
    """
    data = pd.concat(frames, ignore_index=True)
    original_columns = list(data.columns)
    data['timestamp'] = pd.to_datetime(data[['year', 'month', 'day', 'hour']], errors='raise')
    data = data.sort_values(['station', 'timestamp']).reset_index(drop=True)
    duplicate_count = int(data.duplicated(['station', 'timestamp']).sum())
    if duplicate_count:
        raise ValueError(
            f'Tekrarlı istasyon-saat anahtarı bulundu ({duplicate_count} satır); '
            'birleştirme ve günlük toplulaştırmadan önce çözülmesi gerekir.'
        )
    if expected_rows is not None and len(data) != expected_rows:
        raise ValueError(f'Beklenen {expected_rows} satır bulunamadı; {len(data)} satır okundu')
    if data['station'].nunique() != expected_stations:
        raise ValueError(
            f'Beklenen {expected_stations} istasyon bulunamadı; '
            f'{data["station"].nunique()} istasyon okundu'
        )
    gaps = {
        s: int(len(
            pd.date_range(g['timestamp'].min(), g['timestamp'].max(), freq='h')
            .difference(g['timestamp'])
        ))
        for s, g in data.groupby('station', sort=False)
    }
    if any(gaps.values()):
        raise ValueError(f'Eksik zaman damgaları tespit edildi (istasyon -> eksik saat): {gaps}')
    data['date'] = data['timestamp'].dt.normalize()
    checks = {
        'archive_sha256_verified': True,
        'station_csv_count': int(len(frames)),
        'expected_rows': int(len(data)),
        'duplicate_station_hours': 0,
        'missing_timestamps': gaps,
    }
    return data, original_columns, checks


def build_daily_targets(data: pd.DataFrame) -> pd.DataFrame:
    """Günlük PM2.5 hedef tablosunu iki aşamanın ortak kuralıyla üretir.

    Kurallar:
      - Günlük ortalama en az 18 geçerli saat varsa hesaplanır (MIN_PM25_HOURS);
      - Hedef, aynı istasyonun takvimde tam ertesi günüyle eşleştirilir;
      - Eksik hedef doldurulmaz (left merge ile NaN kalır);
      - Örnek bölme (split) hedef tarihine göre yapılır.
    """
    daily = data.groupby(['station', 'date'], as_index=False).agg(
        pm25_mean=('PM2.5', 'mean'),
        pm25_hours=('PM2.5', 'count'),
    )
    daily.loc[daily['pm25_hours'] < MIN_PM25_HOURS, 'pm25_mean'] = float('nan')
    daily['target_date'] = daily['date'] + pd.Timedelta(days=1)
    target = daily[['station', 'date', 'pm25_mean']].rename(
        columns={'date': 'target_date', 'pm25_mean': 'target_pm25_next_day'}
    )
    daily = daily.merge(target, on=['station', 'target_date'], how='left', validate='one_to_one')
    daily['split'] = 'test'
    daily.loc[daily['target_date'] < pd.Timestamp('2016-09-01'), 'split'] = 'validation'
    daily.loc[daily['target_date'] < pd.Timestamp('2016-06-01'), 'split'] = 'train'
    return daily


def load_hourly_data(root: Path, download: bool = False) -> tuple:
    """İndirme -> SHA-256 doğrulama -> CSV okuma -> saatlik kontroller zinciri.

    Dönüş: (data, inventory, original_columns, checks)
    """
    payload = ensure_archive(root, download=download)
    frames, inventory = read_station_frames(payload)
    data, original_columns, checks = validate_and_build_hourly(frames)
    return data, inventory, original_columns, checks
