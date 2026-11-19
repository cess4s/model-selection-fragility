"""Rebuild only figures 3 and 4 from *already verified* Stage 5 CSV/JSON files.

For review when the raw UCI archive is unavailable. Main reproduction remains
`python src/stage5.py` with raw data and Stage 4 targets.
"""
from pathlib import Path
import json
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
report=root/'reports/stage5'
summary=json.loads((report/'summary.json').read_text())
monthly_df=pd.read_csv(report/'monthly_regime_summary.csv')
station_df=pd.read_csv(report/'station_missingness_and_regimes.csv')
corr_df=pd.read_csv(report/'correlations_and_lags.csv')
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9})
# Figure 3 -- exact CSV summary and development-period correlation already validated.
fig,axes=plt.subplots(1,2,figsize=(15,4.8),dpi=160,gridspec_kw={'width_ratios':[1.45,1.]})
m_dates=pd.to_datetime(monthly_df['target_year_month']+'-01')
axes[0].plot(m_dates,monthly_df['target_mean'],color='#1f4e78',marker='o',markersize=4,linewidth=1.8,label='Aylık Ortalama')
axes[0].plot(m_dates,monthly_df['target_median'],color='#2ca02c',linestyle='--',linewidth=1.4,label='Aylık Medyan')
axes[0].fill_between(m_dates,monthly_df['target_median'],monthly_df['target_p95'],color='#9ecae1',alpha=0.35,label='Medyan - p95 Aralığı')
axes[0].axvspan(pd.Timestamp('2015-06-01'),pd.Timestamp('2016-08-31'),color='#ffd92f',alpha=0.18,label='Geliştirme / pilot seçim (15 ay)')
axes[0].axvspan(pd.Timestamp('2016-09-01'),pd.Timestamp('2017-02-28'),color='#fc8d62',alpha=0.22,label='Nihai test dönemi (6 ay; hedef EDA incelendi)')
axes[0].set_title('A) Aylık PM2.5 Rejim Kaymaları (2013-03 – 2017-02)')
axes[0].set_xlabel('Hedef Ay');axes[0].set_ylabel('Günlük PM2.5 (µg/m³)');axes[0].legend(loc='upper left',ncol=2,fontsize=8);axes[0].grid(alpha=.25)
st_order=station_df.sort_values('target_mean')
y=np.arange(len(st_order))
axes[1].barh(y,st_order['target_mean'],color='#3182bd',alpha=.85,label='Ortalama')
axes[1].scatter(st_order['target_median'],y,color='#d95f02',zorder=4,s=36,label='Medyan')
axes[1].set_yticks(y);axes[1].set_yticklabels(st_order['station'])
cor=summary['inter_station_pm25_correlation']['development_period']['pearson_mean']
axes[1].set_title(f'B) İstasyon Ortalamaları (Geliştirme Pearson r={cor:.3f})'.replace(f'{cor:.3f}',f'{cor:.3f}'.replace('.',',')))
axes[1].set_xlabel('Ertesi Gün PM2.5 (µg/m³)');axes[1].legend(loc='lower right');axes[1].grid(axis='x',alpha=.25)
fig.tight_layout()
fig.savefig(report/'fig3_seasonality_and_station_regimes.png',dpi=160,metadata={'Software':'stage5 reporting from verified CSV'})
plt.close(fig)
# Figure 4 -- exact rows of correlations_and_lags; selected lag plot (no invented lags).
fig,axes=plt.subplots(1,2,figsize=(15,4.8),dpi=160)
lag_rows=corr_df[corr_df['feature'].str.match(r'^pm25_(?:mean \(lag 0|lag\d+ \()')].copy()
def gap(label):
 if label.startswith('pm25_mean (lag 0'):return 1
 return int(re.search(r'pm25_lag(\d+)',label).group(1))+1
lag_rows['target_day_gap']=lag_rows['feature'].map(gap)
lag_rows=lag_rows.sort_values('target_day_gap')
axes[0].plot(lag_rows['target_day_gap'],lag_rows['pearson_target_d_plus_1'],marker='o',linestyle=':',markersize=5,color='#1f77b4',linewidth=1.2,label='Pearson r (seçilmiş gecikmeler)')
axes[0].plot(lag_rows['target_day_gap'],lag_rows['spearman_target_d_plus_1'],marker='s',linestyle=':',markersize=4,color='#ff7f0e',linewidth=1.2,label='Spearman rho (seçilmiş gecikmeler)')
axes[0].set_xticks(lag_rows['target_day_gap'])
axes[0].set_title('A) Seçilmiş Gecikmeler: PM2.5 ve Ertesi Gün Hedefi')
axes[0].set_xlabel('Özellik günü ile hedef günü arasındaki fark (gün)')
axes[0].set_ylabel('Korelasyon katsayısı (tüm dönem; betimsel)')
axes[0].legend(loc='upper right',fontsize=8);axes[0].grid(alpha=.25)
cov_rows=corr_df[corr_df['pilot_role'].isin(['pilot_meteoroloji_girdisi','yardimci_kirletici_kapsam_disi'])].copy()
cov_rows['short_name']=[c.split(' ')[0].replace('_mean','').replace('_sum','').upper()+(' [Kapsam Dışı]' if r=='yardimci_kirletici_kapsam_disi' else ' [Pilot Girdi]') for c,r in zip(cov_rows['feature'],cov_rows['pilot_role'])]
cov_rows=cov_rows.sort_values('spearman_target_d_plus_1')
y=np.arange(len(cov_rows))
axes[1].barh(y-.18,cov_rows['spearman_same_day_d'],height=.35,color='#9ecae1',label='Eşzamanlı X(d)–PM2.5(d) [d+1 değeri girilirse sızıntı]')
axes[1].barh(y+.18,cov_rows['spearman_target_d_plus_1'],height=.35,color='#2b5c8f',label='X(d)–PM2.5(d+1) [Tahmin sinyali]')
axes[1].axvline(0,color='black',linewidth=.8)
axes[1].set_yticks(y);axes[1].set_yticklabels(cov_rows['short_name'])
axes[1].set_title('B) Meteoroloji ve Yardımcı Kirleticilerin Spearman Korelasyonu')
axes[1].set_xlabel('Spearman rho')
axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=1,fontsize=7)
axes[1].grid(axis='x',alpha=.25)
fig.tight_layout(rect=(0,.08,1,1))
fig.savefig(report/'fig4_meteorology_lags_and_auxiliary_pollutants.png',dpi=160,metadata={'Software':'stage5 reporting from verified CSV'})
plt.close(fig)
print('Rebuilt figure 3 and figure 4 from verified Stage 5 CSV/JSON.')
