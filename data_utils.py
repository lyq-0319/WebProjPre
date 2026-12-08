"""Reproduce V10/V9-3 Phase 2 sample selection; descriptive weighted statistics."""
from pathlib import Path
import numpy as np
import pandas as pd

MISSING_CODES = {'STATEFIP':[99], 'SEX':[9], 'RACE':[999], 'MARST':[9], 'CLASSWKR':[99], 'EDUC':[0,1,999], 'IND90LY':[0,998], 'OCC10LY':[9999], 'FULLPART':[0,9]}

def read_workers(path, labels_path):
    d = pd.read_csv(path)
    mask = pd.Series(True, index=d.index)
    for col, codes in MISSING_CODES.items():
        mask &= ~d[col].isin(codes)
    mask &= ~d.CLASSWKR.isin([0,13,14,29])
    mask &= d.INCWAGE / (d.WKSWORK1*d.UHRSWORKLY) >= 2.0
    d = d.loc[mask].copy().reset_index(drop=True)
    if not ((d.ASECWT > 0).all() and (d.INCWAGE > 0).all() and d.SEX.isin([1,2]).all()):
        raise ValueError('Unexpected weight, sex or wage values; check the input against the notebook.')
    labels = pd.read_csv(labels_path)
    for col, out in [('STATEFIP','State'),('OCC10LY','Occupation'),('EDUC','Education')]:
        sub = labels[labels.variable==col].drop_duplicates('code')
        mapping = sub.set_index('code').label.to_dict()
        d[out] = d[col].map(mapping).fillna(d[col].astype(str))
    d['Population'] = np.where(d.OCC10LY.between(1005,1107), 'Technology','Non-technology')
    d['Sex'] = d.SEX.map({1:'Men',2:'Women'})
    d['Wage year'] = d.YEAR-1
    d['Age band'] = pd.cut(d.AGE,[24,34,44,54,64],labels=['25–34','35–44','45–54','55–64'])
    return d

def weighted_median(values,weights):
    v=np.asarray(values); w=np.asarray(weights)
    if len(v)==0 or w.sum()<=0: return np.nan
    order=np.argsort(v); v=v[order]; w=w[order]
    return float(v[np.searchsorted(np.cumsum(w),w.sum()/2)])

def summarize(d, minimum=30):
    men=d[d.SEX==1]; women=d[d.SEX==2]
    both=len(men)>=minimum and len(women)>=minimum
    m=weighted_median(men.INCWAGE,men.ASECWT) if both else np.nan
    f=weighted_median(women.INCWAGE,women.ASECWT) if both else np.nan
    return {'n':len(d),'n_men':len(men),'n_women':len(women),
            'share_women':women.ASECWT.sum()/d.ASECWT.sum() if len(d) else np.nan,
            'median_all':weighted_median(d.INCWAGE,d.ASECWT) if len(d)>=minimum else np.nan,
            'median_men':m,'median_women':f,'raw_gap_pct':100*(f/m-1) if both and m>0 else np.nan}

def grouped(d, key):
    rows=[{key:k,**summarize(g)} for k,g in d.groupby(key,observed=True,sort=True)]
    return pd.DataFrame(rows,columns=[key,'n','n_men','n_women','share_women','median_all','median_men','median_women','raw_gap_pct'])

def wage_distribution(d):
    # Common bins in log10 wage; each sex's weights normalized to 100%.
    edges=np.geomspace(1, max(2,float(d.INCWAGE.max()))*1.00001, 45)
    # Midpoints in log coordinates provide equal-width bars on the log scale.
    centers=np.sqrt(edges[:-1]*edges[1:]); rows=[]
    for sex,g in d.groupby('Sex',sort=True):
        counts,_=np.histogram(g.INCWAGE,bins=edges,weights=g.ASECWT)
        for i,c in enumerate(counts):
            rows.append({'Sex':sex,'Wage':centers[i],'Percent':100*c/g.ASECWT.sum(),'Lower':edges[i],'Upper':edges[i]})
    return pd.DataFrame(rows)
