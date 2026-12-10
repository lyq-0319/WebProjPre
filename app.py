"""Technology pay-gap dashboard. Reads the existing notebook exports; no training."""
from pathlib import Path
import hashlib
from datetime import datetime, timezone
import os
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Gender & Pay in Technology', page_icon='📊', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1380px; padding-top: 2.4rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] {border-right:1px solid #dce5eb;}
h1 {letter-spacing: -0.035em;}
[data-testid="stMetricValue"] {font-weight: 650;}
[data-testid="stMetric"] {border:1px solid #dce5eb; border-radius:12px; padding: 14px;}
</style>''', unsafe_allow_html=True)
BLUE, TEAL, ORANGE = '#315F9A', '#00877C', '#C36B32'
SEX_COLORS = {'Men': BLUE, 'Women': ORANGE}
VERSION_COLORS = {'market': BLUE, 'blind': TEAL}
LABELS = {'adj_gap_pct':'Adjusted gap (%)','raw_gap_pct':'Raw gap (%)','median_all':'Median annual wage ($)', 'median_men':'Men’s median wage ($)', 'median_women':'Women’s median wage ($)', 'n':'Sample workers','n_men':'Men in sample','n_women':'Women in sample','share_pct':'Women’s share (%)','workers':'Sample workers','label':'Group','title':'Occupation','group':'Occupation field'}

with st.sidebar:
    st.markdown('### GENDER / PAY')
    st.caption('Research dashboard / V3 · IPUMS CPS ASEC')
    page = st.radio('Explore', ['Overview','Gender pay gap','Salary explorer','US geography','AI fairness','Salary predictor','Methodology'], label_visibility='collapsed')
    st.divider()
    OUT = Path(os.environ.get('PAY_OUTPUT_DIR', str(ROOT/'outputs'))).expanduser()
    st.caption('Data source: repository / outputs')
    if st.button('Refresh files'):
        st.cache_data.clear(); st.cache_resource.clear()
    st.caption('Survey years 2020–2026 · wage years 2019–2025. United States only.')
    st.caption('Nominal US dollars · survey-weighted estimates')

def data_revision():
    h = hashlib.sha256()
    for p in sorted(OUT.glob('*.csv')):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()

@st.fragment(run_every="60s")
def monitor_data():
    current = data_revision()
    previous = st.session_state.get("data_revision")
    st.session_state["data_revision"] = current
    st.caption(f"Data revision: {current[:10]}")
    if previous is not None and current != previous:
        st.rerun()

with st.sidebar:
    monitor_data()
    st.caption('Checks synced files every minute while this page is open.')

@st.cache_data(show_spinner=False, max_entries=64)
def read_csv(path, digest):
    return pd.read_csv(path)

def load(name, cols=(), optional=False):
    path = OUT/name
    if not path.is_file():
        if not optional: st.info(f'Waiting for `{name}`. Copy it into the CSV folder or run the corresponding notebook phase.')
        return None
    try:
        d = read_csv(str(path), hashlib.sha256(path.read_bytes()).hexdigest()).copy()
        missing = set(cols)-set(d.columns)
        if missing: raise ValueError(f'Missing columns: {", ".join(sorted(missing))}')
        if 'raw_ratio' in d and 'raw_gap_pct' not in d: d['raw_gap_pct'] = 100*(d.raw_ratio-1)
        if 'share_women' in d: d['share_pct'] = 100*d.share_women
        if {'n_men','n_women'} <= set(d): d['workers'] = d.n_men + d.n_women
        if 'is_tech' in d:
            d['is_tech'] = d.is_tech.astype(str).str.strip().str.lower().isin(['true','1','1.0'])
        return d
    except Exception as e:
        st.error(f'Cannot read {name}: {e}')
        return None

def chart(fig, height=440):
    fig.update_layout(template='plotly_white', height=height, margin=dict(l=12,r=20,t=45,b=20), legend_title_text='', font=dict(size=13), hoverlabel=dict(namelength=-1))
    st.plotly_chart(fig, use_container_width=True)

def forest(d, label, title):
    d = d.dropna(subset=['adj_gap_pct','ci_low','ci_high']).sort_values('adj_gap_pct',ascending=False).copy()
    if d.empty: st.info('No estimable gaps for this selection.'); return
    d['plus']=(d.ci_high-d.adj_gap_pct).clip(lower=0); d['minus']=(d.adj_gap_pct-d.ci_low).clip(lower=0)
    f=go.Figure(go.Scatter(x=d.adj_gap_pct,y=d[label],mode='markers', marker=dict(color=TEAL,size=9), error_x=dict(type='data',array=d.plus,arrayminus=d.minus), hovertemplate='%{y}<br>Adjusted gap: %{x:.2f}%<extra></extra>'))
    f.add_vline(x=0,line_dash='dash',line_color='#64748B'); f.update_layout(title=title,xaxis_title='Adjusted wage gap, women vs men (%)',yaxis_title='')
    chart(f,max(360,min(1800,35*len(d)+120)))

def wages(d,label, title):
    d=d.dropna(subset=['median_men','median_women']).copy()
    if d.empty: st.info('No wage estimates for this selection.'); return
    d[label]=d[label].astype(str)
    long=d.melt(id_vars=[label],value_vars=['median_men','median_women'],var_name='Sex',value_name='Wage')
    long['Sex']=long.Sex.map({'median_men':'Men','median_women':'Women'})
    f=px.bar(long,x=label,y='Wage',color='Sex',barmode='group',color_discrete_map=SEX_COLORS,title=title,labels={label:'Group','Wage':'Median annual wage ($)'})
    f.update_yaxes(tickprefix='$',rangemode='tozero'); chart(f)

def gap_bars(d,label,title):
    if not {'raw_gap_pct','adj_gap_pct'} <= set(d): return
    long=d.melt(id_vars=[label],value_vars=['raw_gap_pct','adj_gap_pct'],var_name='Measure',value_name='Gap')
    long['Measure']=long.Measure.map({'raw_gap_pct':'Raw','adj_gap_pct':'Adjusted'})
    f=px.bar(long,x=label,y='Gap',color='Measure',barmode='group',color_discrete_map={'Raw':BLUE,'Adjusted':TEAL},title=title,labels={label:'Group','Gap':'Gap (%)'})
    f.add_hline(y=0,line_color='#64748B'); chart(f)

def heading(kicker, title, description):
    st.caption(kicker.upper()); st.title(title); st.markdown(description)

def money(v): return f'${v:,.0f}' if pd.notna(v) else '—'
def percent(v): return f'{v:.1f}%' if pd.notna(v) else '—'

def wage_line(d,label,title):
    d=d.copy(); d[label]=d[label].astype(str)
    f=go.Figure()
    for col,name,color in [('median_men','Men',BLUE),('median_women','Women',ORANGE)]:
        f.add_scatter(x=d[label],y=d[col],name=name,mode='lines+markers',line=dict(color=color,width=3),customdata=d[['n_men','n_women']].to_numpy(),hovertemplate='%{x}<br>$%{y:,.0f}<br>Men: %{customdata[0]:,}<br>Women: %{customdata[1]:,}<extra>%{fullData.name}</extra>')
    f.update_layout(title=title,yaxis_title='Median annual wage (nominal USD)',xaxis_title=label); f.update_yaxes(tickprefix='$',rangemode='tozero'); chart(f)

def overview():
    heading('01 / Overview','Gender and pay gaps in technology','A data story about representation, earnings and algorithmic fairness in the US labour market.')
    pop=load('dashboard_population.csv',['Population','n','share_women','median_all','median_men','median_women','raw_gap_pct'])
    if pop is not None:
        t=pop.loc[pop.Population=='Technology'].iloc[0]; arow=pop.loc[pop.Population=='All workers'].iloc[0]
        a,b,c,e=st.columns(4)
        a.metric('Survey records',f"{arow['n']:,.0f}")
        b.metric('Technology records',f"{t['n']:,.0f}")
        c.metric('Women in technology',percent(100*t.share_women))
        e.metric('Tech median wage',money(t.median_all))
        st.caption('Counts are sample records; wage and representation estimates use survey weights.')
        st.subheader('The wage gap at a glance')
        l,r=st.columns(2)
        with l: wages(pop,'Population','Weighted median annual wages')
        with r:
            f=px.bar(pop,x='Population',y='raw_gap_pct',color='Population',color_discrete_map={'Technology':TEAL,'Non-technology':BLUE,'All workers':'#8190A5'},labels={'raw_gap_pct':'Raw median pay gap (%)'},title='Raw median pay gap',text_auto='.1f'); f.update_layout(showlegend=False); f.add_hline(y=0,line_color='#64748B'); chart(f)
    trends=load('dashboard_breakdowns.csv',['Population','Dimension','label','median_men','median_women','n_men','n_women'])
    if trends is not None:
        sel=st.radio('Show wage trends for',['Technology','Non-technology','All workers'],horizontal=True,key='overview_population')
        g=trends[(trends.Population==sel)&(trends.Dimension=='Wage year')].sort_values('label')
        wage_line(g,'label',f'Median annual wages over time · {sel}')
        st.caption('Nominal USD, not adjusted for inflation. Wage year precedes the survey year by one year.')
    st.subheader('Research questions')
    st.markdown('1. How do earnings and pay gaps vary across technology roles?\n2. How are wages associated with age, education and US states?\n3. How do prediction accuracy and gender-related bias differ between the Market and Blind models?')
    st.info('Scope: United States only. Age is a proxy for experience; the dataset does not support a country comparison.')

def pay_gap():
    heading('02 / Gender pay gap','Who earns more — and why?','Explore occupation-level differences in wages, representation and adjusted gender pay gaps.')
    d=load('stats_occupation.csv',['title','group','is_tech','n_men','n_women','share_women','median_men','median_women','adj_gap_pct','ci_low','ci_high'])
    if d is None: return
    d['Population']=np.where(d.is_tech,'Technology','Non-technology')
    pop=st.radio('Population',['Technology','Non-technology','All occupations'],horizontal=True)
    s=d if pop=='All occupations' else d[d.Population==pop]
    fields=sorted(s.group.dropna().unique()); field=st.selectbox('Occupation field',['All fields']+fields)
    if field!='All fields': s=s[s.group==field]
    q=st.text_input('Search job title'); s=s[s.title.astype(str).str.contains(q,case=False,regex=False)]
    s=s.dropna(subset=['adj_gap_pct']); n=st.slider('Maximum occupations displayed',5,50,20)
    order=st.radio('Order',['Largest negative gap','Largest positive gap','Largest sample'],horizontal=True)
    key='workers' if order=='Largest sample' else 'adj_gap_pct'; s=s.sort_values(key,ascending=order=='Largest negative gap').head(n)
    forest(s,'title','Adjusted pay gaps with 95% confidence intervals')
    wages(s,'title','Weighted median annual wages by occupation')
    a=d.dropna(subset=['adj_gap_pct','share_pct'])
    if not a.empty:
        f=px.scatter(a,x='share_pct',y='adj_gap_pct',size='workers',color='Population',hover_name='title',color_discrete_map={'Technology':TEAL,'Non-technology':BLUE},labels=LABELS,title='Women’s representation and adjusted wage gap · all estimable occupations',size_max=35); f.add_hline(y=0,line_dash='dash'); chart(f)
    p=load('stats_population.csv',['population','adj_gap_pct','ci_low','ci_high'],optional=True)
    if p is not None:
        st.subheader('Pooled estimates by population'); forest(p,'population','Pooled adjusted gaps'); st.dataframe(p,hide_index=True)
        st.caption('Technology controls for exact job code; the other pooled regressions control for occupation field. Comparisons are not like-for-like.')
    else: st.caption('The pooled regression export is missing; use the optional notebook cell after Phase 4.5.')
    st.caption('Only occupations with estimable adjusted gaps are shown in the ranked charts. Negative gaps indicate lower estimated pay for women. Per-occupation regressions control for age, hours, education and survey year; associations do not establish discrimination.')
    with st.expander('View filtered data'): st.dataframe(s,hide_index=True)

def explorer():
    heading('03 / Salary explorer','Explore wages across groups','Compare precomputed survey-weighted estimates without exposing individual records.')
    live,static=st.tabs(['Population explorer','Notebook estimates'])
    with live:
        d=load('dashboard_breakdowns.csv',['Population','Dimension','label','n','n_men','n_women','median_men','median_women','raw_gap_pct'])
        if d is not None:
            a,b=st.columns(2)
            pop=a.selectbox('Population',['Technology','Non-technology','All workers'],key='ex_population')
            dim=b.selectbox('Breakdown',['Age band','Occupation','Education','Wage year'])
            g=d[(d.Population==pop)&(d.Dimension==dim)].copy()
            g['label']=g.label.astype(str)
            if dim=='Occupation': g=g.sort_values('n',ascending=False).head(30)
            selected=st.multiselect('Filter groups',g.label.tolist(),default=g.label.tolist(),key='public_groups')
            g=g[g.label.isin(selected)]
            if dim in ['Age band','Wage year']: wage_line(g,'label',f'Median wages by {dim.lower()}')
            else: wages(g,'label',f'Median wages by {dim.lower()}')
            f=px.bar(g,x='label',y='raw_gap_pct',title='Raw median pay gap',labels={'label':'Group','raw_gap_pct':'Raw gap (%)'},color_discrete_sequence=[TEAL]); f.add_hline(y=0,line_dash='dash'); chart(f)
            st.caption('Estimates are computed separately for each published group. Combining categories does not recompute a median. Age is an imperfect proxy for experience. Sex comparisons require at least 30 records per sex.')
            st.dataframe(g.round(2),hide_index=True)
            st.download_button('Download summary CSV',g.to_csv(index=False),'filtered_salary_summary.csv','text/csv')
    with static:
        st.caption('Precomputed notebook estimates cover all workers. They are not affected by the population explorer filters.')
        dim=st.selectbox('Dimension',['Occupation field','Age band','Education','Wage year','Marital status'])
        file={'Occupation field':'stats_field.csv','Age band':'stats_age.csv','Education':'stats_education.csv','Wage year':'stats_year.csv','Marital status':'stats_marital_gap.csv'}[dim]
        d=load(file,['label','median_men','median_women','raw_ratio','adj_gap_pct'])
        if d is not None:
            if dim=='Wage year':d=d.sort_values('YEAR');d['label']=(d.YEAR-1).astype(str)
            if dim=='Education' and 'EDUC' in d:d=d.sort_values('EDUC')
            d['label']=d.label.astype(str)
            selected=st.multiselect('Filter groups',d.label.tolist(),default=d.label.tolist()); d=d[d.label.isin(selected)]
            wages(d,'label',f'Median wages by {dim.lower()}'); gap_bars(d,'label','Raw and adjusted pay gaps')
            with st.expander('View underlying table'):st.dataframe(d,hide_index=True)
        if dim=='Marital status':
            m=load('stats_marital.csv',['sex','marital_status','pay_vs_never_married_pct','ci_low','ci_high'],optional=True)
            if m is not None:
                m=m.copy(); m['up']=m.ci_high-m.pay_vs_never_married_pct; m['down']=m.pay_vs_never_married_pct-m.ci_low
                f=px.bar(m,x='marital_status',y='pay_vs_never_married_pct',color='sex',barmode='group',error_y='up',error_y_minus='down',color_discrete_map=SEX_COLORS,title='Adjusted pay relative to never-married workers of the same sex',labels={'pay_vs_never_married_pct':'Adjusted difference (%)','marital_status':'Marital status'});chart(f)
                st.caption('Association, not a causal effect of marriage.')

FIPS=dict(zip([1,2,4,5,6,8,9,10,11,12,13,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,44,45,46,47,48,49,50,51,53,54,55,56], 'AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()))
def geography():
    heading('04 / Geography','The US wage landscape','Explore wage levels and gender pay gaps across the United States. This is a within-country comparison.')
    pop=st.radio('Population',['Technology','Non-technology','All workers'],horizontal=True,key='geo_population')
    if pop=='All workers':
        d=load('stats_state.csv',['STATEFIP','label','median_all','raw_ratio','adj_gap_pct'])
        metrics=['median_all','raw_gap_pct','adj_gap_pct']
    else:
        d=load('dashboard_states.csv',['Population','STATEFIP','label','median_all','raw_gap_pct','share_pct','n','n_men','n_women'])
        if d is None: return
        d=d[d.Population==pop].copy()
        metrics=['median_all','raw_gap_pct','share_pct']
        st.caption('Technology and non-technology maps are descriptive. No state-specific adjusted regression is estimated for these subgroups. Wage gaps are suppressed if either sex has fewer than 30 records.')
    if d is None:return
    d['State']=pd.to_numeric(d.STATEFIP,errors='coerce').map(FIPS)
    metric=st.selectbox('Map measure',metrics,format_func=lambda x:LABELS[x]); m=d.dropna(subset=['State',metric])
    if m.empty: st.info('No groups meet the data requirements.');return
    kw={'color_continuous_scale':'Blues'} if metric in ['median_all','share_pct'] else {'color_continuous_scale':'RdBu','color_continuous_midpoint':0}
    f=px.choropleth(m,locations='State',locationmode='USA-states',scope='usa',color=metric,hover_name='label',hover_data=['n','n_men','n_women'],labels=LABELS,title=f'{pop} · {LABELS[metric]}',**kw);chart(f,510)
    st.caption('Grey or uncoloured states have no displayed estimate. All amounts are nominal US dollars.')
    st.dataframe(d[['label','n','n_men','n_women',metric]].sort_values(metric,ascending=False).rename(columns=LABELS).round(2),hide_index=True)

def fairness():
    heading('05 / AI fairness','Can salary be predicted fairly?','The Market model uses sex as an input; the Blind model does not. Removing sex alone does not guarantee fairness.')
    d=load('model_evaluation_by_technology.csv',['Version','Population','Group','Workers','MAE ($)','RMSE ($)','Bias ($)','R2 on log wage'])
    if d is not None:
        pop=st.radio('Test population',['Technology','Non-technology'],horizontal=True)
        g=d[d.Population==pop]; metric=st.selectbox('Metric',['MAE ($)','RMSE ($)','Bias ($)','R2 on log wage'])
        f=px.bar(g,x='Group',y=metric,color='Version',barmode='group',color_discrete_map=VERSION_COLORS,hover_data=['Workers'],category_orders={'Group':['All','Men','Women']},title=f'{pop} · {metric}'); chart(f)
        st.caption('Survey-weighted test metrics. Positive dollar bias means overprediction; negative means underprediction. R² is computed on log wages.')
        st.dataframe(g,hide_index=True)
    fdata=load('model_flip_by_field.csv',['field','predicted_ratio_women_vs_men','workers'])
    if fdata is not None:
        fdata['gap_pct']=100*(fdata.predicted_ratio_women_vs_men-1)
        f=px.bar(fdata.sort_values('gap_pct',ascending=False),x='gap_pct',y='field',orientation='h',color_discrete_sequence=[TEAL],hover_data=['workers'],labels={'gap_pct':'Predicted wage ratio minus 1 (%)','field':'Occupation field'},title='Flip test · change only the sex input'); f.add_vline(x=0,line_dash='dash'); chart(f,max(480,len(fdata)*28+100))
        st.caption('Market model: geometric-average ratio of predicted (1+wage) for female vs male inputs. Not a causal effect.')
    st.markdown('**Interpretation:** accuracy differences, residual gaps and sensitivity to sex are distinct measures. None alone establishes whether an allocation decision is fair.')

@st.cache_resource(show_spinner='Loading the model...')
def load_model():
    import json, joblib
    model_file = next((p for p in [ROOT/'best_salary_ensemble.joblib', OUT.parent/'best_salary_ensemble.joblib'] if p.is_file()), None)
    options_file = OUT/'dropdown_options.json'
    if model_file is None or not options_file.is_file():
        return None, None
    return joblib.load(model_file), json.loads(options_file.read_text())

def predictor():
    heading('06 / Salary predictor','Compare model estimates','Explore historical wage predictions for the same profile. This is a research demonstration, not a salary offer or a recommendation.')
    bundle, opt = load_model()
    if bundle is None:
        st.info('The model file (best_salary_ensemble.joblib) or outputs/dropdown_options.json is not in the repository yet.')
        return
    from predict import predict_all

    pairs_file = OUT/'occupation_industries.json'
    pairs = json.loads(pairs_file.read_text()) if pairs_file.is_file() else {}

    def pick(label, key, only=None, suffix=''):
        items = opt[key]
        if only:
            order = {c: i for i, c in enumerate(only)}
            items = sorted([i for i in items if i['code'] in order], key=lambda i: order[i['code']]) or items
        names = [i['label'] for i in items]
        return items[names.index(st.selectbox(label, names, key='pred_'+key+suffix))]['code']

    c1, c2 = st.columns(2)
    with c1:
        occ = pick('Occupation', 'OCC10LY')
        ind = pick('Industry', 'IND90LY', only=pairs.get(str(occ)), suffix='_'+str(occ))
        if pairs.get(str(occ)):
            st.caption('Industries shown are the ones where this occupation appears in the data, most common first.')
        educ = pick('Education', 'EDUC')
        cls = pick('Type of employer', 'CLASSWKR')
        fullpart = pick('Full-time or part-time', 'FULLPART')
    with c2:
        state = pick('State', 'STATEFIP')
        marst = pick('Marital status', 'MARST')
        race = pick('Race', 'RACE')
        age = st.slider('Age', opt['AGE']['min'], opt['AGE']['max'], 35)
        weeks = st.slider('Weeks worked in the year', 1, 52, 52)
        hours = st.slider('Usual hours per week', opt['UHRSWORKLY']['min'], min(opt['UHRSWORKLY']['max'], 80), 40)
    if st.button('Estimate', type='primary'):
        person = {'YEAR': 2026, 'STATEFIP': state, 'AGE': age, 'RACE': race, 'MARST': marst, 'CLASSWKR': cls,
                  'EDUC': educ, 'IND90LY': ind, 'OCC10LY': occ, 'WKSWORK1': weeks, 'UHRSWORKLY': hours, 'FULLPART': fullpart}
        r = predict_all(person, bundle)
        a, b, c = st.columns(3)
        a.metric('As a woman', money(r['as_woman']['median_estimate']))
        b.metric('As a man', money(r['as_man']['median_estimate']))
        c.metric('If sex did not matter', money(r['ignoring_sex']['median_estimate']))
        st.caption(f"Same profile, woman vs man: {r['woman_vs_man_pct']:+.1f}%. Median estimates of annual wage and salary in nominal US dollars. "
                   'The first two show what the labour market has paid each group; the third comes from the gender-blind model. '
                   'Typical error is large (see Methodology). Associations, not causal effects.')

def methodology():
    heading('07 / Methodology','Data, methods and limitations','A transparent summary of the research design.')
    st.markdown('''**Data.** IPUMS CPS ASEC survey years 2020–2026 (prior-year wages). Wage and salary employees aged 25–64 with positive wage income, after the notebook’s cleaning rules. Technology is defined by computer-related occupation codes 1005–1107, not employer industry.

**Website data.** Only precomputed aggregate tables are published. The offline export uses the Phase 2 sample selection, including the $2 implied hourly wage threshold. Small-group wage comparisons require 30 records per sex. Pooled regressions use Phase 4.4–4.5 and are saved as stats_population.csv.\n\n**Statistics.** ASEC survey-weighted medians; weighted least squares on log wages with HC1 robust standard errors. Per-occupation estimates require at least 30 workers of each sex. Regression controls vary by analysis.

**Models.** LightGBM and CatBoost blend, with and without sex as an explicit feature. Household-grouped train/validation/test split. Evaluation uses the held-out test set and survey weights.

**Limitations.** US only; age is a proxy for experience; nominal wages are not inflation-adjusted; observed sex is binary in the analyzed dataset. Adjusted gaps are associations, not causal estimates. Gender-blind models may still learn proxy information. Pooled technology regression uses exact occupation while other pooled regressions use broad fields. HC1 intervals do not fully account for survey design.

**Source.** IPUMS CPS (https://cps.ipums.org/cps/). See the notebook and its data documentation for the complete analysis.''')

{'Overview':overview,'Gender pay gap':pay_gap,'Salary explorer':explorer,'US geography':geography,'AI fairness':fairness,'Salary predictor':predictor,'Methodology':methodology}[page]()
