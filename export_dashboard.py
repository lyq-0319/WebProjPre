"""Run offline with authorized microdata. Export only descriptive aggregate tables."""
import argparse
from pathlib import Path
import pandas as pd
from data_utils import read_workers, summarize, grouped

def export(data, labels, output):
    d=read_workers(data, labels)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    populations=[('Technology',d[d.Population=='Technology']),('Non-technology',d[d.Population=='Non-technology']),('All workers',d)]
    overview=[]; breakdown=[]; states=[]
    for pop,g in populations:
        overview.append({'Population':pop,**summarize(g)})
        for dim in ['Age band','Occupation','Education','Wage year']:
            h=grouped(g,dim).rename(columns={dim:'label'})
            # Keep only groups with sufficient sample coverage for both sexes.
            h=h[(h.n_men>=30)&(h.n_women>=30)].copy()
            h['Population']=pop; h['Dimension']=dim; breakdown.append(h)
        h=grouped(g,'STATEFIP');h['label']=h.STATEFIP.map(g.drop_duplicates('STATEFIP').set_index('STATEFIP').State)
        h=h[(h.n_men>=30)&(h.n_women>=30)].copy();h['Population']=pop;h['share_pct']=h.share_women*100;states.append(h)
    tables={'dashboard_population.csv':pd.DataFrame(overview),'dashboard_breakdowns.csv':pd.concat(breakdown,ignore_index=True),'dashboard_states.csv':pd.concat(states,ignore_index=True)}
    for name,frame in tables.items():
        tmp=output/(name+'.tmp'); frame.to_csv(tmp,index=False);tmp.replace(output/name)
        print(f'{name}: {len(frame)} aggregate rows')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--labels',required=True);p.add_argument('--out',default='outputs');a=p.parse_args();export(a.data,a.labels,a.out)
