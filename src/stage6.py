"""Run the fixed Stage 6 next-day PM2.5 baseline pilot."""
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_info
from xgboost import XGBRegressor

from features import KEYS, TARGET, build_daily_inputs, build_features
from rawdata import MIN_PM25_HOURS, digest, load_hourly_data, load_manifest
from stage5 import verify_targets_match

ROOT = Path(__file__).resolve().parents[1]
PHASES = {'validation': 'train', 'forward': 'refit'}
ALL_STATIONS = 'all_stations'
PREDICTION_GROUP = ['selection_month', 'model', 'phase']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def split_bounds(month, dates):
    forward = pd.Timestamp(f'{month}-01')
    validation = forward - pd.DateOffset(months=dates['validation_months'])
    return {
        'train': (validation - pd.DateOffset(months=dates['training_months']), validation),
        'validation': (validation, forward),
        'refit': (forward - pd.DateOffset(months=dates['refit_months']), forward),
        'forward': (forward, forward + pd.DateOffset(months=1)),
    }


def prepare_splits(matrix, month, dates, stations):
    partitions, records = {}, []
    for name, (start, end) in split_bounds(month, dates).items():
        rows = matrix.loc[matrix['target_date'].ge(start) & matrix['target_date'].lt(end)]
        require(not rows.empty, f'{month} {name}: geçerli hedef yok.')
        observed = set(rows['station'])
        records.append({
            'selection_month': month, 'split': name,
            'start_inclusive': start, 'end_exclusive': end,
            'n_rows': len(rows), 'n_stations': len(observed),
            'expected_stations': len(stations),
            'missing_stations': ', '.join(sorted(stations - observed)),
        })
        partitions[name] = rows

    for phase, training in PHASES.items():
        require(partitions[training]['target_date'].max() < partitions[phase]['target_date'].min(),
                f'{month}: {training} ve {phase} hedefleri çakışıyor.')
    require(partitions['validation']['target_date'].max() < partitions['forward']['target_date'].min(),
            f'{month}: doğrulama ve ileri ay hedefleri çakışıyor.')
    return partitions, records


def make_pipeline(model, columns, config):
    categories = config['features']['categorical']
    numbers = [name for name in columns if name not in categories]
    numeric_steps = [('median', SimpleImputer(strategy='median'))]
    if model == 'Ridge':
        numeric_steps.append(('scale', StandardScaler()))
    preprocess = ColumnTransformer([
        ('numeric', Pipeline(numeric_steps), numbers),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categories),
    ])
    settings = config['models'][model]
    if model == 'Ridge':
        estimator = Ridge(**settings)
    elif model == 'Random Forest':
        estimator = RandomForestRegressor(random_state=config['seed'], **settings)
    else:
        estimator = XGBRegressor(random_state=config['seed'], **settings)
    return Pipeline([('preprocess', preprocess), ('model', estimator)])


def fit_predict(model, train, evaluation, columns, config):
    if model == 'Persistence':
        last = evaluation['pm25_lag_0']
        if last.isna().any():
            fallback = train['pm25_observed'].median()
            require(np.isfinite(fallback), 'Persistence: eğitimde geçerli PM2.5 gözlemi yok.')
            last = last.fillna(fallback)
        return last.to_numpy(), None
    missing = train[columns].columns[train[columns].isna().all()]
    require(missing.empty, f'Eğitimde hiç gözlenmeyen özellikler: {missing.tolist()}')
    pipeline = make_pipeline(model, columns, config)
    pipeline.fit(train[columns], train[TARGET])
    return pipeline.predict(evaluation[columns]), pipeline.named_steps['preprocess']


def compute_metrics(predictions):
    error = predictions['y_pred'] - predictions['y_true']
    scores = (
        predictions.assign(absolute=error.abs(), squared=error.pow(2))
        .groupby([*PREDICTION_GROUP, 'station'], as_index=False, sort=False)
        .agg(mae=('absolute', 'mean'), mse=('squared', 'mean'), n_rows=('absolute', 'size'))
    )
    scores['rmse'] = np.sqrt(scores.pop('mse'))
    macro = scores.groupby(PREDICTION_GROUP, as_index=False, sort=False).agg(
        mae=('mae', 'mean'), rmse=('rmse', 'mean'),
        n_rows=('n_rows', 'sum'), n_stations=('station', 'size'),
    )
    return pd.concat(
        [scores.assign(scope='station', n_stations=1),
         macro.assign(scope=ALL_STATIONS, station='')],
        ignore_index=True,
    )[[*PREDICTION_GROUP, 'scope', 'station', 'mae', 'rmse', 'n_rows', 'n_stations']]


def validation_winner(metrics, selection):
    mae = metrics.loc[metrics['scope'].eq(ALL_STATIONS)].set_index('model')['mae']
    best = mae.min()
    return next(model for model in selection['tie_order'] if mae[model] <= best + selection['tie_atol'])


def run_pilot(matrix, columns, config, months, stations):
    models = config['selection']['tie_order']
    predictions, splits, winners = [], [], {}
    for month in months:
        partitions, records = prepare_splits(matrix, month, config['dates'], stations)
        splits.extend(records)
        for phase, training in PHASES.items():
            evaluation = partitions[phase]
            expected = evaluation[KEYS].reset_index(drop=True)
            phase_predictions = []
            for model in models:
                try:
                    values, _ = fit_predict(model, partitions[training], evaluation, columns, config)
                    require(len(values) == len(expected) and np.isfinite(values).all(),
                            'Eksik, sonsuz veya yanlış sayıda tahmin.')
                except Exception as exc:
                    raise RuntimeError(f'Başarısız koşu: {month} / {phase} / {model}') from exc
                result = evaluation[KEYS + [TARGET]].rename(columns={TARGET: 'y_true'}).assign(
                    selection_month=month, model=model, seed=config['seed'], phase=phase, y_pred=values,
                )
                pd.testing.assert_frame_equal(result[KEYS].reset_index(drop=True), expected)
                phase_predictions.append(result)
            phase_predictions = pd.concat(phase_predictions, ignore_index=True)
            if phase == 'validation':
                winners[month] = validation_winner(compute_metrics(phase_predictions), config['selection'])
            predictions.append(phase_predictions)

    predictions = pd.concat(predictions, ignore_index=True)[
        ['selection_month', 'model', 'seed', 'phase', *KEYS, 'y_true', 'y_pred']
    ]
    require(not predictions.duplicated([*PREDICTION_GROUP, *KEYS]).any(), 'Yinelenen tahmin anahtarları.')
    require(np.isfinite(predictions[['y_true', 'y_pred']]).all().all(), 'Sonlu olmayan hedef veya tahmin.')
    require(predictions.groupby(PREDICTION_GROUP).ngroups == len(months) * len(models) * len(PHASES),
            'En az bir ay/model/bölüm koşusu eksik.')
    metrics = compute_metrics(predictions)
    metrics['validation_winner'] = metrics['model'].eq(metrics['selection_month'].map(winners))
    return predictions, metrics, pd.DataFrame(splits), winners


def check_data_and_preprocessing(config):
    dates = pd.date_range('2014-01-01', periods=12)
    hourly = pd.MultiIndex.from_product([['A', 'B'], dates, range(24)], names=['station', 'date', 'hour'])
    hourly = hourly.to_frame(index=False)
    a = hourly['station'].eq('A')
    hourly['PM2.5'] = np.where(a, hourly['date'].dt.day * 10.0, 1000.0)
    hourly.loc[a & hourly['date'].isin(dates[[0, 2]]) & hourly['hour'].ge(17), 'PM2.5'] = np.nan
    hourly.loc[a & hourly['date'].eq(dates[3]) & hourly['hour'].ge(18), 'PM2.5'] = np.nan
    for column in ('PM10', 'SO2', 'NO2', 'CO', 'O3', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM'):
        hourly[column] = hourly['date'].dt.day.astype(float)
    hourly['wd'] = np.where(hourly['hour'].lt(12), 'NNW', 'NNE')

    wind_order = config['features']['wind_direction_order']
    daily = build_daily_inputs(hourly, wind_order)
    day_a = daily.loc[daily['station'].eq('A')].set_index('date')
    require(day_a.loc[dates[2], 'pm25_hours'] == 17 and pd.isna(day_a.loc[dates[2], 'pm25_mean']),
            '17 saatlik gün geçersiz olmalı.')
    require(day_a.loc[dates[3], 'pm25_hours'] == 18 and day_a.loc[dates[3], 'pm25_mean'] == 40,
            '18 saatlik gün geçerli olmalı.')
    require(pd.isna(day_a.loc[dates[1], TARGET]) and day_a.loc[dates[2], TARGET] == 40,
            'Eksik veya ertesi gün hedefi yanlış eşleşti.')
    require(day_a.loc[dates[2], 'target_date'] == dates[3], 'Hedef tarihi d+1 olmalı.')
    np.testing.assert_allclose(day_a.loc[dates[3], ['wd_sin', 'wd_cos']].to_numpy(dtype=float),
                               [0, np.cos(np.pi / 8)], atol=1e-12)

    matrix, dictionary = build_features(daily, config)
    columns = dictionary['feature'].tolist()
    first_a = matrix.loc[matrix['station'].eq('A')].iloc[0]
    require(first_a['date'] == dates[6] and pd.isna(first_a['pm25_lag_6']) and first_a['pm25_lag_4'] == 20,
            'Takvim gecikmesi veya istasyon içi geçmiş doldurma yanlış.')
    np.testing.assert_allclose(first_a['pm25_mean_mean_7d'], 260 / 6)

    cutoff = dates[7]
    future = hourly['date'].gt(cutoff)
    changed = hourly.copy()
    changed.loc[future, ['PM2.5', 'TEMP', 'PRES', 'DEWP', 'RAIN', 'WSPM']] = 90000.0
    changed.loc[future, 'wd'] = 'S'
    changed_matrix, _ = build_features(build_daily_inputs(changed, wind_order), config)
    pd.testing.assert_frame_equal(
        matrix.loc[matrix['date'].le(cutoff), [*KEYS, *columns[1:]]],
        changed_matrix.loc[changed_matrix['date'].le(cutoff), [*KEYS, *columns[1:]]],
    )

    train = matrix.loc[matrix['target_date'].le(cutoff)]
    validation = matrix.loc[matrix['target_date'].gt(cutoff)]
    altered = validation.copy()
    altered['station'] = 'C'
    altered['month'] = 12
    altered['pm25_lag_0'] = 100000.0
    altered[TARGET] = 100000.0
    _, original = fit_predict('Ridge', train, validation, columns, config)
    _, modified = fit_predict('Ridge', train, altered, columns, config)
    numeric = [transform.named_transformers_['numeric'] for transform in (original, modified)]
    for step, attribute in [('median', 'statistics_'), ('scale', 'mean_'), ('scale', 'scale_')]:
        np.testing.assert_array_equal(*(getattr(item.named_steps[step], attribute) for item in numeric))
    categories = [transform.named_transformers_['categorical'].categories_ for transform in (original, modified)]
    for before, after in zip(*categories):
        np.testing.assert_array_equal(before, after)

    missing_today = validation.assign(pm25_lag_0=np.nan)
    fallback, _ = fit_predict('Persistence', train, missing_today, columns, config)
    np.testing.assert_array_equal(fallback, 535.0)
    return {
        '17_18_hour_boundary': True, 'exact_next_day_and_missing_target': True,
        'station_isolation_and_calendar_lags': True, 'circular_wind': True,
        'future_observations_leave_past_features_unchanged': True,
        'validation_changes_leave_training_preprocessing_unchanged': True,
        'persistence_training_median_fallback': True,
    }


def check_metric_math():
    toy = pd.DataFrame({
        'selection_month': '2015-06', 'model': 'Persistence', 'phase': 'validation',
        'station': ['A', 'A', 'B'], 'y_true': [10, 10, 10], 'y_pred': [10, 14, 18],
    })
    scores = compute_metrics(toy)
    np.testing.assert_allclose(scores['mae'], [2, 8, 5])
    np.testing.assert_allclose(scores['rmse'], [np.sqrt(8), 8, (np.sqrt(8) + 8) / 2])
    np.testing.assert_array_equal(scores['n_rows'], [2, 1, 3])
    np.testing.assert_array_equal(scores['n_stations'], [1, 1, 2])


def check_june_bounds(dates):
    expected = {
        'train': ('2014-03-01', '2015-03-01'),
        'validation': ('2015-03-01', '2015-06-01'),
        'refit': ('2014-06-01', '2015-06-01'),
        'forward': ('2015-06-01', '2015-07-01'),
    }
    actual = {name: tuple(str(date.date()) for date in bounds)
              for name, bounds in split_bounds('2015-06', dates).items()}
    require(actual == expected, 'Haziran pilot bölmeleri görev belgesindeki tarihlerle uyuşmuyor.')


def render_report(config, dictionary, splits, metrics):
    dates = config['dates']
    summaries = metrics.loc[metrics['scope'].eq(ALL_STATIONS)]
    report = [
        '# Aşama 6 | Ertesi gün PM2.5 pilotu',
        '',
        'Her istasyon için yerel takvimde gün d sonunda, o ana kadar bilinen ölçümlerle '
        'd+1 günlük ortalama PM2.5 tahmin edildi. Hedef gününde en az '
        f"{dates['min_target_pm25_hours']} geçerli saat gerekir. Eksik hedefler boş bırakıldı ve skorlanmadı.",
        '',
        '## Özellikler ve ön işleme',
        '',
        f"Geçmiş penceresi {config['features']['history_interval']} (iki uç dahil). "
        f"İlk uygun özellik tarihi, Aşama 5’teki sınır olan {dates['first_feature_date']}. "
        'Özellikler önce her istasyonun tam günlük takviminde oluşturuldu. Geçerli ertesi gün hedefi '
        'bulunmayan günler geçmiş hesaplarına dahil edildi. Pilot girdileri PM2.5, meteoroloji, '
        'takvim ve istasyon kimliğinden oluşur. Günlük yağış toplamı gözlenen saatleri kapsar.',
        '',
        'Rüzgâr yönü 16 yönlü pusulada saatlik sinüs ve kosinüse çevrildi. Her bileşen için önce '
        'günlük, ardından yedi günlük ortalama alındı. Eksik girdiler aynı istasyonun son geçerli '
        'ölçümünden ileri taşındı. Kapsama, doldurma öncesi geçerli saat oranıdır. 17 saatlik bir '
        'PM2.5 gününün kapsaması 17/24, günlük PM2.5 ortalaması ise eksiktir.',
        '',
        'Öğrenen modeller aynı özellikleri kullandı. Her eğitimde medyanlar ve one-hot kategorileri '
        'yalnız o eğitim bölümünde öğrenildi. Ridge’in sayısal ölçekleyicisi de o bölümde öğrenildi. '
        'Doğrulama ve ileri ayda yalnız bu dönüşümler uygulandı. Persistence gün d ortalamasını, '
        'eksikse aynı istasyonun son geçerli günlük ortalamasını kullanır. İstasyonda önceki '
        'ölçüm de yoksa ilgili eğitim bölümünde gözlenen günlük PM2.5 değerlerinin medyanını kullanır.',
        '',
        '| Özellik | Birim | Kullanılan tarihler |',
        '|---|---|---|',
    ]
    report.extend(f'| `{row.feature}` | {row.unit} | {row.dates} |'
                  for row in dictionary.itertuples(index=False))
    report.extend([
        '',
        '## Hedef tarihine göre bölmeler',
        '',
        'Başlangıç dahil, bitiş hariçtir. Doğrulama için önceki 12 aylık eğitim ve izleyen üç '
        'aylık doğrulama kullanıldı. Dört aday ileri ay başlamadan önce ortak son 12 ayda '
        'yeniden kuruldu. Ay içinde eğitim tekrarlanmadı. Günlük tahminler o günün sonuna '
        'kadar elde edilen gerçek gözlemleri kullanır.',
        '',
        '| İleri ay | Bölüm | Başlangıç | Bitiş (hariç) | Satır | İstasyon | Eksik istasyon |',
        '|---|---|---|---|---:|---:|---|',
    ])
    split_labels = {'train': 'Eğitim', 'validation': 'Doğrulama', 'refit': 'Yeniden eğitim', 'forward': 'İleri ay'}
    for row in splits.itertuples(index=False):
        missing = row.missing_stations or '—'
        report.append(f'| {row.selection_month} | {split_labels[row.split]} | {row.start_inclusive:%Y-%m-%d} '
                      f'| {row.end_exclusive:%Y-%m-%d} | {row.n_rows} | {row.n_stations}/{row.expected_stations} '
                      f'| {missing} |')
    selection = config['selection']
    report.extend([
        '',
        '## Doğrulama ve ileri ay skorları',
        '',
        'MAE ana metrik, RMSE yardımcı metriktir (µg/m³). Her metrik önce istasyon bazında '
        'hesaplandı, sonra istasyon skorlarının eşit ağırlıklı ortalaması alındı. '
        f"Seçim yalnız doğrulama MAE’sine göre yapıldı. Eşitlik toleransı {selection['tie_atol']:g}, "
        f"öncelik sırası {' → '.join(selection['tie_order'])}.",
        '',
    ])
    for phase, label in [('validation', 'Doğrulama'), ('forward', 'İleri ay')]:
        report.extend([
            f'### {label}',
            '',
            '| İleri ay | Model | MAE | RMSE | İstasyon | Satır | Doğrulamada seçildi |',
            '|---|---|---:|---:|---:|---:|---|',
        ])
        for row in summaries.loc[summaries['phase'].eq(phase)].itertuples(index=False):
            selected = 'Evet' if row.validation_winner else '—'
            report.append(f'| {row.selection_month} | {row.model} | {row.mae:.3f} | {row.rmse:.3f} '
                          f'| {row.n_stations} | {row.n_rows} | {selected} |')
        report.append('')

    report.extend(['## Persistence karşılaştırması ve sınırlılıklar', ''])
    forward = summaries.loc[summaries['phase'].eq('forward')]
    for month, rows in forward.groupby('selection_month', sort=False):
        picked = rows.loc[rows['validation_winner']].iloc[0]
        baseline = rows.loc[rows['model'].eq('Persistence'), 'mae'].iloc[0]
        report.append(f"- **{month}** Doğrulamada seçilen {picked['model']} için ileri ay MAE "
                      f"{picked['mae']:.3f}, Persistence için {baseline:.3f} µg/m³ "
                      f"(seçilen − Persistence: {picked['mae'] - baseline:+.3f}).")
    report.extend([
        '',
        'Bu sonuçlar Pekin’deki 12 istasyon ve üç ileri ayla sınırlıdır. Yalnız geçerli hedefi '
        'olan günler skorlandı. Uzun kesintilerde ileri taşınan girdiler eskimiş olabilir. '
        'Üç aylık pilot genel model üstünlüğünü veya model seçimi kırılganlığı hipotezini kanıtlamaz.',
        '',
        '## Tekrar üretim',
        '',
        'Ayarlar [configs/stage6.json](../../configs/stage6.json) dosyasında sabittir. '
        'Bölmeler [splits.csv](splits.csv), tahminler [predictions.csv](predictions.csv), skorlar '
        '[metrics.csv](metrics.csv), çalışma kaydı [environment.json](environment.json) ve '
        'kontroller [checks.json](checks.json) dosyalarında kayıtlıdır.',
        '',
    ])
    return '\n'.join(report)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def environment(config_path, config, started):
    code_files = ['src/rawdata.py', 'src/stage4.py', 'src/stage5.py', 'src/features.py',
                  'src/stage6.py', 'requirements.txt']
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    target_file = ROOT / 'data/processed/daily_targets.csv'
    return {
        'python': sys.version,
        'platform': platform.platform(),
        'packages': dict(sorted((dist.metadata['Name'], dist.version) for dist in metadata.distributions())),
        'openmp_libraries': [
            {'file': Path(item['filepath']).name, 'sha256': digest(Path(item['filepath']).read_bytes())}
            for item in threadpool_info() if item['user_api'] == 'openmp'
        ],
        'seed': config['seed'],
        'config': str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
        'config_sha256': digest(config_path.read_bytes()),
        'data_sha256': {
            'data/raw/beijing.zip': load_manifest(ROOT)['sha256'],
            'data/processed/daily_targets.csv': digest(target_file.read_bytes()),
        },
        'code_version': {
            'git_head': revision.stdout.strip() or None,
            'source_sha256': {name: digest((ROOT / name).read_bytes()) for name in code_files},
        },
        'selection_months': config['selection_months'],
        'device': 'CPU',
        'command': 'python src/stage6.py --config configs/stage6.json',
        'started_at_utc': started.isoformat(),
        'finished_at_utc': datetime.now(timezone.utc).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/stage6.json'))
    parser.add_argument('--debug', action='store_true', help='Run only the configured debug month.')
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    config_path = args.config.resolve()
    config = json.loads(config_path.read_text(encoding='utf-8'))
    require(config['dates']['min_target_pm25_hours'] == MIN_PM25_HOURS,
            'Aşama 6 hedef eşiği ortak Aşama 4 kuralıyla uyuşmalı.')
    data_checks = check_data_and_preprocessing(config)
    check_metric_math()
    check_june_bounds(config['dates'])
    hourly, _, _, archive_checks = load_hourly_data(ROOT)
    daily = build_daily_inputs(hourly, config['features']['wind_direction_order'])
    targets = pd.read_csv(ROOT / 'data/processed/daily_targets.csv', parse_dates=['date', 'target_date'])
    target_checks = verify_targets_match(targets, daily)
    matrix, dictionary = build_features(daily, config)
    columns = dictionary['feature'].tolist()
    stations = set(daily['station'])
    months = [config['debug_month']] if args.debug else config['selection_months']

    predictions, metrics, splits, winners = run_pilot(matrix, columns, config, months, stations)
    if args.debug:
        print(f"Hata ayıklama başarılı: {months[0]}, {len(predictions)} tahmin, "
              f"doğrulama kazananı {winners[months[0]]}.")
        return

    repeated_predictions, repeated_metrics, repeated_splits, repeated_winners = run_pilot(
        matrix, columns, config, months, stations,
    )
    tolerance = config['reproducibility']
    pd.testing.assert_frame_equal(predictions, repeated_predictions, **tolerance)
    pd.testing.assert_frame_equal(metrics, repeated_metrics, **tolerance)
    pd.testing.assert_frame_equal(splits, repeated_splits)
    require(winners == repeated_winners, 'Tekrarda doğrulama kazananları değişti.')

    output = ROOT / 'reports/stage6'
    output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output / 'predictions.csv', index=False, lineterminator='\n')
    metrics.to_csv(output / 'metrics.csv', index=False, lineterminator='\n')
    splits.to_csv(output / 'splits.csv', index=False, lineterminator='\n')
    stored = pd.read_csv(output / 'predictions.csv')
    from_csv = compute_metrics(stored)
    stored_validation = from_csv.loc[from_csv['phase'].eq('validation')]
    stored_winners = {month: validation_winner(rows, config['selection'])
                      for month, rows in stored_validation.groupby('selection_month', sort=False)}
    require(stored_winners == winners, 'Kayıtlı tahminlerden hesaplanan doğrulama seçimi değişti.')
    from_csv['validation_winner'] = from_csv['model'].eq(from_csv['selection_month'].map(stored_winners))
    pd.testing.assert_frame_equal(metrics, from_csv, **tolerance)
    stored_metrics = pd.read_csv(output / 'metrics.csv', keep_default_na=False)
    pd.testing.assert_frame_equal(from_csv, stored_metrics, **tolerance)
    report = render_report(config, dictionary, splits, from_csv)
    (output / 'baseline_report.md').write_text(report, encoding='utf-8')

    write_json(output / 'environment.json', environment(config_path, config, started))
    write_json(output / 'checks.json', {
        'data_and_leakage': {
            **data_checks, 'raw_data': archive_checks, 'stage4_target_agreement': target_checks,
            'matrix_rows_before_pilot_splits': len(matrix), 'model_feature_count': len(columns),
        },
        'fair_evaluation': {
            'shared_station_date_keys': True, 'duplicate_prediction_keys': 0,
            'target_dates_non_overlapping': True, 'june_split_example_matches': True, 'finite_predictions': True,
            'manual_station_macro_mae_rmse': True,
            'coverage_gaps': splits.loc[splits['missing_stations'].ne(''),
                                        ['selection_month', 'split', 'missing_stations']].to_dict('records'),
        },
        'pilot': {
            'selection_months': months, 'models': config['selection']['tie_order'],
            'debug_month': config['debug_month'], 'completed_model_phase_runs': predictions.groupby(PREDICTION_GROUP).ngroups,
            'prediction_rows': len(predictions), 'validation_winners': winners,
        },
        'reproducibility': {
            'tolerance': tolerance, 'repeat_predictions_match': True, 'repeat_metrics_match': True,
            'repeat_validation_winners_match': True, 'saved_metrics_recompute_from_saved_predictions': True,
            'report_scores_generated_from_saved_predictions': True,
            'max_abs_prediction_difference_on_repeat': float(
                (predictions['y_pred'] - repeated_predictions['y_pred']).abs().max()
            ),
        },
    })
    print(f'Pilot başarılı: {len(months)} ay, {len(predictions)} tahmin. Çıktılar reports/stage6/.')


if __name__ == '__main__':
    main()
