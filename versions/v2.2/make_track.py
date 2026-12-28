"""Rebuild track.json: the scorecard on the board (walk-forward, 2020 on). Run season_test.py and make_calib.py first."""
import json,numpy as np,pandas as pd
from backtest import score,D
from yards import Dist
import extra,ratings
from backtest import wf,MF
F=pd.read_parquet(f'{D}/feat.parquet');S=range(2020,2027);T=F[F.season.isin(S)&F.result.notna()&F.elo_d.notna()&F.spread_line.notna()]
rows=[('October model (rebuilt stand-in)',F.om,12.1),('Public QB-adjusted Elo',F.elo_d+1.6*F.hf,13.2),('Version 2.0',F.m0,13.2),('Version 2.1 on its own',F.m,13.2),('Sportsbook closing line',F.spread_line,13.2)];M=[]
for n,p,sd in rows:
    r=score(T,p[T.index],sd,n);M.append(dict(name=n,mae=round(r['MAE'],2),win=round(100*r['win%'],1),brier=round(r['brier'],4),me=n.startswith('Version 2.1')));print(n,r['n'],round(r['MAE'],3),round(r['RMSE'],3),round(r['win%'],4),round(r['brier'],4))
d=(F.m-F.spread_line)[T.index];c=np.sign(T.result-T.spread_line);k=(d.abs()>=3)&(c!=0);hit=(np.sign(d[k])==c[k]).mean();a=(d!=0)&(c!=0);print('ats all',(np.sign(d[a])==c[a]).mean(),a.sum(),'3+',hit,k.sum())
x=(F.m-F.spread_line)[T.index];y=T.result-T.spread_line;print('k',(x*y).sum()/(x*x).sum(),y.std()/np.sqrt((x*x).sum()))
o=pd.read_parquet(f'{D}/pl_oos.parquet')
def tab(p,y,b):
    g=pd.DataFrame(dict(p=p,y=y)).groupby(pd.cut(p,b),observed=True).agg(p=('p','mean'),y=('y','mean'),n=('y','size'));return [[int(round(100*a)),int(round(100*e)),int(n)] for a,e,n in g.itertuples(index=False) if n>=60]
q=o[o.p_atd.notna()&o.atd.notna()];cal=[dict(t='Anytime touchdown',r=tab(q.p_atd.values,q.atd.values,[.05,.15,.25,.35,.45,.55,.8]))]
for t,l,name in(('recy',50,'50+ receiving yards'),('ruy',50,'50+ rushing yards (RBs)'),('pay',250,'250+ passing yards')):
    A=[]
    for s in(2023,2024,2025,2026):
        ds=Dist(o[o.season<s]);z=o[(o.season==s)&o['p_'+t].notna()&o[t].notna()&(o['p_'+t]>.05)];z=z[z.pos=='RB'] if t=='ruy' else z;A.append(pd.DataFrame(dict(p=[ds.prob(t,u,l) for u in z['p_'+t]],y=(z[t].values>=l)*1.)))
    A=pd.concat(A);cal.append(dict(t=name,r=tab(A.p.values,A.y.values,[.05,.15,.25,.35,.45,.55,.65,.75,.9])))
J=json.load(open('season_test.json'))
json.dump(dict(models=M,cal=cal,season=J,draft4=dict(season=2026,won=149,games=236),combo=json.load(open('combo_test.json')),text=f"Tested on {len(T):,} games from the start of the 2020 season through the afternoon games on Dec. 27, 2026. For each season the model learned only from earlier seasons, and for each game it saw only what was known before kickoff. It doesn't beat the closing line, and neither did the public model tested here.",ats=f"when the two differed by 3 or more points, the model's side covered {100*hit:.1f}% of {int(k.sum())} games since 2020, and this season its side covered {J['all']['ats'][0]} of {sum(J['all']['ats'])} overall. You need about 52.4% to break even at normal odds."),open('track.json','w'),indent=1,ensure_ascii=False)
print(json.dumps(cal))
