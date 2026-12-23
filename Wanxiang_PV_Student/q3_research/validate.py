"""Time-ordered local validation and fixed-vs-dynamic window ablation."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import solution
DATA = ROOT / 'train.csv'
OUT = Path(__file__).resolve().parent

def cases_for(train_all):
    cutoff = train_all.time.min() + pd.Timedelta(days=365-32)
    cases=[]; truth=[]
    tail=train_all[train_all.time>=cutoff]
    for site,d in tail.groupby('site', sort=True):
        d=d.sort_values('time').reset_index(drop=True)
        for i in range(4):
            c=d.iloc[i*768:(i+1)*768]
            cases.append((f'{site}{i+1:02d}',c.iloc[:-96].copy(),c.iloc[-96:,:5].copy()))
            truth.append(c.iloc[-96:].copy())
    return train_all[train_all.time<cutoff].copy(), cases, pd.concat(truth,ignore_index=True)

def nmae(pred, truth):
    return float(np.mean(np.abs(pred-truth.power_mw.to_numpy())/truth.capacity_mw.to_numpy())*100)

def main():
    np.random.seed(solution.SEED)
    data=pd.read_csv(DATA,parse_dates=['time'])
    training,cases,truth=cases_for(data)
    fitted=solution.fit(training)
    rows=[]; preds=[]
    for cid,h,f in cases:
        site=f.site.iloc[0]
        naive=h.power_mw.to_numpy()[-96:]
        p3=solution.predict_fixed(fitted,h,f,3)
        p7=solution.predict_fixed(fitted,h,f,7)
        pdyn=solution.predict(fitted,h,f)
        ix=int(cid[1:])-1
        y=truth[(truth.site==site)].iloc[ix*96:(ix+1)*96].power_mw.to_numpy()
        std=solution._day_std(f)
        # Gate threshold is learned from the 7-day training examples for this site.
        threshold=fitted[7]['threshold'][site]
        scene='stable' if std<=threshold else 'volatile'
        for method,p in [('SeasonalNaive',naive),('Ridge-3d',p3),('Ridge-7d',p7),('Dynamic-3/7d',pdyn)]:
            rows.append({'case_id':cid,'site':site,'forecast_day':str(pd.Timestamp(f.time.iloc[0]).date()),
                         'scene':scene,'nwp_ghi_day_std':std,'gate_threshold':threshold,
                         'method':method,'nMAE_percent':np.mean(np.abs(p-y)/f.capacity_mw.to_numpy())*100})
        for j,(ts,actual) in enumerate(zip(f.time,y)):
            preds.append({'case_id':cid,'site':site,'time':ts,'actual_mw':actual,
                          'SeasonalNaive':naive[j],'Ridge-3d':p3[j],'Ridge-7d':p7[j],'Dynamic-3/7d':pdyn[j]})
    detail=pd.DataFrame(rows); detail.to_csv(OUT/'case_scores.csv',index=False)
    pd.DataFrame(preds).to_csv(OUT/'validation_predictions.csv',index=False)
    summary=(detail.groupby(['scene','method'],as_index=False).agg(n_cases=('case_id','nunique'),nMAE_percent=('nMAE_percent','mean')))
    overall=(detail.groupby('method',as_index=False).agg(n_cases=('case_id','nunique'),nMAE_percent=('nMAE_percent','mean')))
    summary.to_csv(OUT/'scene_summary.csv',index=False); overall.to_csv(OUT/'overall_summary.csv',index=False)
    print('Validation: chronological cutoff',training.time.max(),'| test-like local validation days 2025-12-07, 15, 23, 31; no shuffle')
    print('Cases:',len(cases),'sites:',sorted(data.site.unique()),'seed:',solution.SEED)
    print('Per-case NWP scene threshold: each site median daytime nwp_ghi std from 7-day training examples')
    print('Overall mean of per-case nMAE (%):')
    print(overall.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('Scene mean of per-case nMAE (%):')
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.6f}'))
if __name__=='__main__': main()

