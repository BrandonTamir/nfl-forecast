"""Extra pregame signals: starters who are out (not QBs), and real wind and temperature.
Who is out comes only from the injury report, the roster and the 90-minute inactives. It never uses who ended up with snaps:
that version tested better, but only because it peeked at the game."""
import pandas as pd,numpy as np,re,os
from ratings import D
fix={'SD':'LAC','OAK':'LV','STL':'LA'}
GRP={'T':'OL','G':'OL','C':'OL','OL':'OL','OT':'OL','OG':'OL','WR':'SK','TE':'SK','RB':'SK','HB':'SK','FB':'SK','DE':'FR','DT':'FR','NT':'FR','DL':'FR','LB':'FR','OLB':'FR','ILB':'FR','MLB':'FR','EDGE':'FR','CB':'DB','S':'DB','SS':'DB','FS':'DB','DB':'DB'}
G4=('OL','SK','FR','DB')
def out_sets(g,last,extra=None):
    """(game,team) -> (out per injury report, rostered incl. inactives, active after inactives), as pfr ids"""
    pl=pd.read_parquet(f'{D}/players.parquet');m=pl[pl.pfr_id.notna()].drop_duplicates('gsis_id').set_index('gsis_id').pfr_id;S={}
    for y in range(2018,last+1):
        i=pd.read_parquet(f'{D}/injuries_{y}.parquet');r=pd.read_parquet(f'{D}/roster_weekly_{y}.parquet');i['p']=i.gsis_id.map(m);r['p']=r.gsis_id.map(m).fillna(r.pfr_id);r['team']=r.team.replace(fix);i['team']=i.team.replace(fix)
        f=lambda d:{k:set(x.p.dropna()) for k,x in d.groupby(['team','week'])}
        O=f(i[i.report_status.isin(['Out','Doubtful'])]);B=f(r[r.status.isin(['ACT','INA'])]);A=f(r[r.status=='ACT'])
        for q in g[g.season==y].itertuples():
            for t in(q.home_team,q.away_team):
                o=set(O.get((t,q.week),()))
                if extra and extra[0]==y and extra[1]==q.week: o|={m.get(z) for z in extra[2]}
                S[q.game_id,t]=(o,B.get((t,q.week)),A.get((t,q.week)))
    return S
def missing(g,last,sunday=(),extra=None):
    """starters lost now, compared with how many the team has usually been missing. sunday: seasons judged on the injury report alone, before inactives"""
    sets=out_sets(g,last,extra);s=pd.concat([pd.read_parquet(f'{D}/snap_counts_{y}.parquet',columns=['game_id','season','week','team','pfr_player_id','position','offense_pct','defense_pct']) for y in range(2018,last+1)])
    s['team']=s.team.replace(fix);s['g']=s.position.map(GRP);s=s[s.g.notna()&s.pfr_player_id.notna()];s['sh']=np.where(s.g.isin(['OL','SK']),s.offense_pct,s.defense_pct).astype(float);s=s[s.sh>0];out=[]
    sch=pd.concat([g[['game_id','season','week','home_team']].rename(columns={'home_team':'team'}),g[['game_id','season','week','away_team']].rename(columns={'away_team':'team'})]);sch=sch[sch.season>=2018]
    byt={t:{k:dict(zip(x.pfr_player_id,zip(x.sh,x.g))) for k,x in d.groupby('game_id')} for t,d in s.groupby('team')}
    for t,d in sch.sort_values(['season','week']).groupby('team'):
        ls=None
        for i,(gid,ss,w) in enumerate(d[['game_id','season','week']].itertuples(index=False)):
            if ss!=ls: ew,seen,grp={}, {}, {};hist={k:[] for k in G4}
            ls=ss;cur=byt.get(t,{}).get(gid,{});O,B,A=sets.get((gid,t),(set(),None,None));r=dict(game_id=gid,team=t)
            for k in G4:
                now=full=0.
                for p,e in ew.items():
                    if grp[p]!=k or e<.4 or i-seen[p]>9: continue
                    off=lambda R:(p in O) or (R is not None and len(R)>30 and p not in R)
                    full+=e*off(A);now+=e*off(B if ss in sunday else A)
                h=hist[k];b=0.
                if h: z=.5**(np.arange(len(h))[::-1]/6);b=float((np.array(h)*z).sum()/z.sum())
                r['mis_'+k]=now-b if h else 0.;h.append(full)
            for p,(x,k) in cur.items(): ew[p]=.6*ew[p]+.4*x if p in ew else x;seen[p]=i;grp[p]=k
            out.append(r)
    return pd.DataFrame(out)
def weather(last):
    W=[]
    for y in range(2015,last+1):
        p=pd.read_parquet(f'{D}/pbp_{y}.parquet',columns=['game_id','weather']).drop_duplicates('game_id');p['w2']=pd.to_numeric(p.weather.str.extract(r'(\d+)\s*mph',flags=re.I)[0],errors='coerce');p['t2']=pd.to_numeric(p.weather.str.extract(r'Temp:?\s*(-?\d+)',flags=re.I)[0],errors='coerce');W.append(p[['game_id','w2','t2']])
    return pd.concat(W).set_index('game_id')
def add(F,M,wx,wind=None):
    F=F.copy();F['hf']=(F.location!='Neutral').astype(int);M=M.set_index(['game_id','team'])
    for k in G4:
        s=M['mis_'+k];h=pd.Series([s.get((a,b),0.) for a,b in zip(F.game_id,F.home_team)],index=F.index);a=pd.Series([s.get((x,b),0.) for x,b in zip(F.game_id,F.away_team)],index=F.index);F[f'mis{k}_d']=(h-a).clip(-3,3)
    F['dome2']=(F.roof.isin(['dome','closed'])|(F.roof.isna()&F.home_team.isin(['ATL','DAL','HOU','IND','ARI'])))*1
    w=F.game_id.map(wx.w2);w=w.where(w<45).fillna(F.wind)
    if wind: w=w.fillna(F.game_id.map(wind))
    F['wind2']=np.where(F.dome2==1,0,(w.fillna(7)-8).clip(0,20));t=F.game_id.map(wx.t2).fillna(F.temp).fillna(60);F['cold2']=np.where(F.dome2==1,0,(40-t).clip(0,40));return F
