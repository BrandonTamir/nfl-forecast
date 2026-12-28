"""Replay a season week by week: python season_test.py 2026
Fits on earlier seasons only. Each week sees the injury report but not the inactives, like a Sunday-morning run."""
import sys,json,numpy as np,pandas as pd
import ratings,extra
from ratings import D
from backtest import wf,MF,TF,MF0,TF0,old_style
from scores import grid,summary,fit
import players2 as p2
from players import box
Y=int(sys.argv[1]) if len(sys.argv)>1 else 2026
F=ratings.build();g,_,_=ratings.load();wx=extra.weather(Y);M=extra.missing(g,Y,sunday=(Y,));F=extra.add(F,M,wx);S=range(2018,Y+1);mr=lambda d:.5*d.result+.5*d.spread_line;mt=lambda d:.5*d.total+.5*d.total_line
F['m']=wf(F,MF,mr,100,S);F['mt']=wf(F,TF,mt,100,S);F['m0']=wf(F,MF0,mr,100,S);F['mt0']=wf(F,TF0,mt,100,S);om,_=old_style(F);F['om']=om
Mi=extra.missing(g,Y);Fi=extra.add(F,Mi,wx);F['mi']=wf(Fi,MF,mr,100,[Y]);F.to_parquet(f'{D}/feat.parquet')
P=fit(F[(F.season<Y)&F.result.notna()&F.spread_line.notna()]);T=F[(F.season==Y)&(F.game_type=='REG')&F.result.notna()&F.spread_line.notna()].copy()
wp=lambda a,b:(lambda s:s['home']+s['tie']/2)(summary(grid(a,b,P)));y=np.where(T.result>0,1,np.where(T.result<0,0,.5));T['y']=y;ip=lambda m:np.where(m<0,-m/(-m+100),100/(m+100))
for c in('m','m0','mi','om'): T['p_'+c]=[wp(a,b) for a,b in zip(T[c],T.total_line)]
T['p_ml']=ip(T.home_moneyline)/(ip(T.home_moneyline)+ip(T.away_moneyline));T['p_line']=[wp(a,b) for a,b in zip(T.spread_line,T.total_line)]
def rec(p,l,a,d): 
    x=np.sign((d[p]-d[l]).round(6));c=np.sign(d[a]-d[l]);k=(x!=0)&(c!=0);return [int((x==c)[k].sum()),int((x!=c)[k].sum())]
def row(d,n):
    nt=d.result!=0;w=lambda c:int(((d[c]>0)==(d.result>0))[nt].sum());e=lambda c:float((d[c]-d.result).abs().mean());b=lambda c:float(((d['p_'+c]-d.y)**2).mean());f=lambda c:float((d[c]-d.total).abs().mean())
    return dict(week=n,games=int(nt.sum()),win={c:w(c) for c in('om','m0','m','mi','spread_line')},mae={c:e(c) for c in('om','m0','m','mi','spread_line')},brier={c:b(c) for c in('om','m0','m','mi','line','ml')},ats=rec('m','spread_line','result',d),ou=rec('mt','total_line','total',d),tmae={c:f(c) for c in('mt0','mt','total_line')})
W=[row(d,int(w)) for w,d in T.groupby('week')];A=row(T,'all')
x,v=box();G=F.set_index('game_id');G=G[G.season>=2018];u=p2.features(p2.table(x,G,{z:('rep' if z==Y else 'ina') for z in range(2018,Y+1)}),v,G)
u=p2.fit_predict(u,Y,('recy','rec','ruy','pay','patd','atd'));q=u[(u.season==Y)&u.use&u.played&u.game_id.isin(T.game_id)].copy();q.to_parquet(f'{D}/season_players.parquet');T.to_parquet(f'{D}/season_games.parquet')
def prow(d,n):
    z=dict(week=n);a=d[d.p_atd.notna()];z['atd']=dict(n=len(a),said=float(a.p_atd.mean()),hit=float(a.atd.mean()),brier=float(((a.p_atd-a.atd)**2).mean()));t=a[a.p_atd>=.5];z['top']=[int(t.atd.sum()),len(t),float(t.p_atd.sum())]
    for t,k in(('recy',d.l_tgt>=3),('ruy',(d.l_car>=5)&(d.pos=='RB')),('pay',d.pos=='QB')): s=d[k&d['p_'+t].notna()];z[t]=[float((s['p_'+t]-s[t]).abs().mean()),float((s['l_'+t].fillna(0)-s[t]).abs().mean()),len(s)]
    return z
PW=[prow(d,int(w)) for w,d in q.groupby('week')];PA=prow(q,'all');J=dict(season=Y,weeks=W,all=A,players=PW,players_all=PA);json.dump(J,open('season_test.json','w'),indent=1)
print('wk  g  oct v2.0 new book |  MAE oct v2.0  new  book | ATS    O/U')
for r in W+[A]: print(f"{str(r['week']):>3} {r['games']:3d} {r['win']['om']:4d} {r['win']['m0']:4d} {r['win']['m']:3d} {r['win']['spread_line']:4d} | {r['mae']['om']:6.2f} {r['mae']['m0']:5.2f} {r['mae']['m']:5.2f} {r['mae']['spread_line']:5.2f} | {r['ats'][0]}-{r['ats'][1]}  {r['ou'][0]}-{r['ou'][1]}")
print('after inactives',A['win']['mi'],round(A['mae']['mi'],3));print('brier',{k:round(z,4) for k,z in A['brier'].items()});print('total MAE',A['tmae'])
for r in PW+[PA]: print(r['week'],'TD said',round(r['atd']['said'],3),'hit',round(r['atd']['hit'],3),'brier',round(r['atd']['brier'],4),'50%+ picks',r['top'][:2],'exp',round(r['top'][2],1),{t:[round(z,1) for z in r[t]] for t in('recy','ruy','pay')})
