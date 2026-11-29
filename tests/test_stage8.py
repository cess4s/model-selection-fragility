"""Stage 8 protocol, score, leakage and output tests without the UCI archive."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
import stage8 as s8
from features import TARGET, build_daily_inputs


def config():
    return json.loads((ROOT/'configs/stage8.json').read_text(encoding='utf-8'))


def toy_daily(c):
    dates = pd.date_range('2013-03-01','2015-06-30')
    hourly = pd.MultiIndex.from_product([['A','B'], dates, range(24)],
                                        names=['station','date','hour']).to_frame(index=False)
    days = (hourly['date']-dates[0]).dt.days.to_numpy()
    signal = 40 + 12*np.sin(days/9) + 6*hourly['station'].eq('B') + hourly['hour']/10
    hourly['PM2.5'] = signal
    for name in ('PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM'):
        hourly[name] = signal + 10
    hourly['wd'] = 'NNE'
    hourly.loc[hourly['station'].eq('A') & hourly['date'].eq(pd.Timestamp('2015-04-10')), 'PM2.5'] = np.nan
    return build_daily_inputs(hourly,c['features']['wind_direction_order'])


class Stage8ProtocolTests(unittest.TestCase):
    def test_plan_size_and_bounds(self):
        c=config(); s8.validate_config(c); plan=s8.make_plan(c,s8.MONTHS,42)
        self.assertEqual(len(plan),480)
        self.assertEqual(plan['phase'].value_counts().to_dict(),{'validation':420,'forward':60})
        self.assertEqual(plan.groupby(['selection_month','setup_id','phase']).size().unique().tolist(),[4])
        self.assertTrue(plan['eval_end_exclusive'].le(pd.Timestamp('2016-09-01')).all())
        j=plan.loc[plan['selection_month'].eq('2015-06') & plan['model'].eq('Ridge')].set_index('setup_id')
        self.assertEqual(j.loc['base','fit_start'],pd.Timestamp('2014-03-01'))
        self.assertEqual(j.loc['train24','fit_start'],pd.Timestamp('2013-03-01'))
        self.assertEqual(j.loc['val1','eval_start'],pd.Timestamp('2015-05-01'))
        self.assertEqual(j.loc['forward_common','fit_start'],pd.Timestamp('2014-06-01'))
        self.assertEqual(j.loc['forward_common','fit_end_exclusive'],pd.Timestamp('2015-06-01'))
        for setup in c['setups'][1:]:
            self.assertEqual(sum(setup[k]!=c['setups'][0][k] for k in ('training_months','validation_months','history_days')),1)

    def test_all_histories_causal_and_train_only(self):
        self.assertTrue(all(s8.check_all_histories(config()).values()))

    def test_config_keeps_stage6_model_settings(self):
        c = config()
        base = json.loads((ROOT/'configs/stage6.json').read_text(encoding='utf-8'))
        self.assertEqual(c['models'],base['models'])
        self.assertEqual(c['selection'],base['selection'])
        self.assertEqual(c['features'],base['features'])
        self.assertEqual(c['dates'],base['dates'])

    def test_macro_scores(self):
        p=pd.DataFrame(dict(selection_month='2015-06', setup_id='base', phase='validation', model='Ridge',
                            seed=42,station=['A','A','B'],y_true=[0,0,0],y_pred=[0,4,8]))
        macro=s8.compute_scores(p).query("scope=='all_stations'").iloc[0]
        self.assertAlmostEqual(macro.mae,5)
        self.assertAlmostEqual(macro.rmse,(np.sqrt(8)+8)/2)
        self.assertEqual(macro.n_stations,2)

    def test_reject_changed_protocol(self):
        c=config(); c['setups'][0]['training_months']=11
        with self.assertRaises(ValueError): s8.validate_config(c)


class Stage8OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=config()
        cls.daily=toy_daily(cls.c)
        cls.matrices,_=s8.build_matrices(cls.daily,cls.c,42)
        cls.plan=s8.make_plan(cls.c,['2015-06'],42)

    def test_32_runs_on_synthetic_data(self):
        c=copy.deepcopy(self.c)
        # Reduce estimator count ONLY for this test. Production JSON remains frozen.
        c['models']['Random Forest']['n_estimators']=2
        c['models']['XGBoost']['n_estimators']=2
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            plan=s8.make_plan(c,['2015-06'],42)
            checks=s8.run_experiments(plan,self.matrices,self.daily,c,output)
            self.assertEqual(checks['completed_model_runs'],32)
            self.assertTrue(checks['common_model_keys_and_targets'])
            self.assertTrue(checks['scores_recomputed_from_saved_predictions'])
            splits=pd.read_csv(output/'splits.csv')
            self.assertEqual(len(splits),16)
            warmup=splits.query("setup_id=='train24' and split=='fit'").iloc[0]
            self.assertEqual(warmup.days_before_common_warmup,28)
            self.assertEqual(warmup.first_target,'2013-03-29')
            preds=pd.read_csv(output/'predictions.csv',parse_dates=['date','target_date'])
            with self.assertRaises((ValueError,AssertionError)):
                s8.verify_predictions(preds.iloc[1:],self.plan,c)

    def test_failed_run_is_logged(self):
        plan=self.plan.loc[self.plan['setup_id'].eq('base')]
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            def fake(model,train,evaluation,columns,config):
                if model=='Ridge': raise ValueError('test failure')
                return np.zeros(len(evaluation)),None
            with patch.object(s8,'fit_predict',side_effect=fake):
                with self.assertRaisesRegex(ValueError,'1 failed runs'):
                    s8.run_experiments(plan,self.matrices,self.daily,self.c,output)
            log=pd.read_csv(output/'run_log.csv')
            self.assertEqual(log.status.value_counts().to_dict(),{'ok':3,'failed':1})
            self.assertIn('test failure',log.loc[log.status.eq('failed'),'error'].iloc[0])


if __name__=='__main__': unittest.main()
