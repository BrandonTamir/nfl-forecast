import pandas as pd,numpy as np,sys
from scipy.stats import norm
from sklearn.linear_model import Ridge
from ratings import build,D,load
MF=['epa_d','pepa_d','sr_d','ed_d','pts_d','mkt_d','st_d','qbchg_d','qbchs_d','qb_d','elo_d','eloqb_d','hf','rest_d','bye_d','short_d']
MF0,TF0=list(MF),['epa_s','pepa_s','sr_s','pts_s','mkt_s','plays_s','qbchg_s','qbchs_s','windx','cold','dome','playoff']   # v2.0, kept for comparison
MF=MF0+['mq_d','misOL_d','misSK_d','misFR_d','misDB_d']
TF=['epa_s','pepa_s','sr_s','pts_s','mkt_s','mq_s','plays_s','qbchg_s','qbchs_s','wind2','cold2','dome2','playoff']
def old_style(F,B=60.,k=10.):
    """Stand-in for the October model: this season's EPA only, pulled to league average (strength fitted to the Week 6 board), 2-pt home edge, no QB/rest/last-year info."""
    g,tg,q=load();o=[]
    r=F[['game_id','season','week','home_team','away_team','hf']]
    out={}
    for (s,w),u in r.groupby(['season','week']):
        p=tg[(tg.season==s)&(tg.week<w)]
        if len(p)==0: 
            for i in u.game_id: out[i]=(0,0)
            continue
        m=p.epa.mean();a=p.groupby('posteam').epa.agg(['sum','size']);b=p.groupby('defteam').epa.agg(['sum','size'])
        of=B*(a['sum']-m*a['size'])/(a['size']+k);de=B*(b['sum']-m*b['size'])/(b['size']+k)
        for t in u.itertuples():
            h,x=t.home_team,t.away_team;ph=of.get(h,0)+de.get(x,0);pa=of.get(x,0)+de.get(h,0)
            out[t.game_id]=(ph-pa,ph+pa)
    return F.game_id.map(lambda i:out[i][0])+2*F.hf,F.game_id.map(lambda i:out[i][1])
def wf(F,cols,target,alpha,seasons,clip=None,wtgt=None):
    """fit on all earlier seasons, predict each season"""
    P=pd.Series(np.nan,index=F.index)
    for s in seasons:
        tr=F[(F.season<s)&F.result.notna()&F.spread_line.notna()&F[cols].notna().all(axis=1)];te=F[(F.season==s)&F[cols].notna().all(axis=1)]
        mu,sd=tr[cols].mean(),tr[cols].std()+1e-9
        y=tr[target] if isinstance(target,str) else target(tr)
        m=Ridge(alpha=alpha).fit((tr[cols]-mu)/sd,y);P[te.index]=m.predict((te[cols]-mu)/sd)
    return P
def score(F,pred,sd,name,line='spread_line',act='result'):
    d=F[pred.notna()&F[act].notna()&F[line].notna()];p=pred[d.index];e=d[act]-p
    r=dict(model=name,n=len(d),MAE=e.abs().mean(),RMSE=(e**2).mean()**.5,vs_line=(p-d[line]).abs().mean())
    if act=='result':
        y=np.where(d.result>0,1,np.where(d.result<0,0,.5));pr=norm.cdf(p/sd);r['brier']=((pr-y)**2).mean();nt=d.result!=0;r['win%']=((p>0)==(d.result>0))[nt].mean()
    diff=p-d[line];cov=np.sign(d[act]-d[line]);b=(cov!=0)&(diff.abs()>1e-9)
    for t in(0,2,4):
        k=b&(diff.abs()>=t);r[f'ats{t}']=(np.sign(diff[k])==cov[k]).mean();r[f'n{t}']=k.sum()
    return r
if __name__=='__main__':
    F=pd.read_parquet(f'{D}/feat.parquet');F['hf']=(F.location!='Neutral').astype(int)
    S=range(2020,2027)
    om,ot=old_style(F)
    R=[]
    T=F[F.season.isin(S)&(F.result.notna())]
    R.append(score(T,om[T.index],12.1,'old-style (this season EPA only)'))
    R.append(score(T,(F.elo_d+F.eloqb_d*0+1.6*F.hf)[T.index],13.2,'538-style QB Elo (public)'))
    for a in(30,100,300):
        R.append(score(T,wf(F,MF,'result',a,S)[T.index],13.2,f'new, target=result a{a}'));R.append(score(T,wf(F,MF,'spread_line',a,S)[T.index],13.2,f'new, target=line a{a}'))
        R.append(score(T,wf(F,MF,lambda d:.5*d.result+.5*d.spread_line,a,S)[T.index],13.2,f'new, mixed a{a}'))
    nomk=[c for c in MF if c!='mkt_d'];R.append(score(T,wf(F,nomk,'spread_line',100,S)[T.index],13.2,'new w/o any market info, tgt line'))
    R.append(score(T,wf(F,nomk,'result',100,S)[T.index],13.2,'new w/o any market info, tgt result'))
    R.append(score(T,F.spread_line[T.index],13.2,'CLOSING LINE'))
    pd.set_option('display.width',250);print(pd.DataFrame(R).round(4).to_string())
    R=[score(T,(ot+T.total.mean())[T.index],10,'old-style','total_line','total')]
    for a in(100,300): 
        for tg in('total','total_line'): R.append(score(T,wf(F,TF,tg,a,S)[T.index],10,f'new tgt {tg} a{a}','total_line','total'))
    R.append(score(T,F.total_line[T.index],10,'CLOSING','total_line','total'));print(pd.DataFrame(R).round(4).to_string())
