"""Player projections v2.1. Tested the way it's really used: the active list comes from the roster and injury report, never from who ended up playing."""
import pandas as pd,numpy as np,os
import lightgbm as lgb
from players import box,D,YRS,fix,mask,model as _model,FS as FS0
def rosters(seasons):
    """one row per rostered QB/RB/WR/TE per week. rep = expected to play per roster + injury report; ina = same, after the 90-minute inactives"""
    R=[]
    for y in seasons:
        r=pd.read_parquet(f'{D}/roster_weekly_{y}.parquet',columns=['season','week','team','position','status','full_name','gsis_id','draft_number','entry_year']);i=pd.read_parquet(f'{D}/injuries_{y}.parquet',columns=['week','gsis_id','report_status'])
        r['pos']=r.position.replace({'FB':'RB','HB':'RB'});r=r[r.pos.isin(['QB','RB','WR','TE'])&r.gsis_id.notna()];o=set(map(tuple,i[i.report_status.isin(['Out','Doubtful'])][['week','gsis_id']].values))
        out=np.array([(a,b) in o for a,b in zip(r.week,r.gsis_id)]);r['rep']=r.status.isin(['ACT','INA'])&~out;r['ina']=(r.status=='ACT')&~out;R.append(r)
    r=pd.concat(R).drop_duplicates(['season','week','gsis_id']);r['posteam']=r.team.replace(fix);return r.rename(columns={'gsis_id':'pid','full_name':'player'})
def snaps(seasons):
    pl=pd.read_parquet(f'{D}/players.parquet');m=pl[pl.pfr_id.notna()].drop_duplicates('pfr_id').set_index('pfr_id').gsis_id;S=[]
    for y in seasons:
        s=pd.read_parquet(f'{D}/snap_counts_{y}.parquet');S.append(s[(s.offense_snaps>0)&s.position.isin(['QB','RB','WR','TE','FB','HB'])][['game_id','pfr_player_id','offense_pct']])
    s=pd.concat(S);s['pid']=s.pfr_player_id.map(m);return s[s.pid.notna()].drop_duplicates(['game_id','pid']).rename(columns={'offense_pct':'snap'})[['game_id','pid','snap']]
def table(x,G,modes,extra_out=None,extra_in=None):
    """modes: {season: 'ina' or 'rep'}"""
    r=rosters(range(2018,max(modes)+1));gm=G.reset_index()[['game_id','season','week','home_team','away_team']];a=pd.concat([gm.rename(columns={'home_team':'posteam','away_team':'defteam'}),gm.rename(columns={'away_team':'posteam','home_team':'defteam'})])
    r['live']=np.where(r.season.map(modes).fillna('ina')=='rep',r.rep,r.ina)
    if extra_out is not None:
        n=r.player.str.lower();k=(r.season==extra_out[0])&(r.week==extra_out[1]);r.loc[k&n.isin(extra_out[2]),'live']=False;r.loc[k&n.isin(extra_out[3]),'live']=True
    L=r[r.live].merge(a,on=['season','week','posteam'])[['game_id','season','week','posteam','defteam','pid','pos','player','draft_number','entry_year']];L['live']=True
    P=x.merge(snaps(YRS),on=['game_id','pid'],how='outer');pp=r.drop_duplicates('pid',keep='last').set_index('pid')
    P=P[P.game_id.isin(G.index)];meta=a.set_index(['game_id','posteam']).defteam
    # played but not on the list (call-ups): keep their history, never project them
    t=r.set_index(['season','week','pid']).posteam;P['season']=P.game_id.str[:4].astype(int);P['week']=P.game_id.map(G.week)
    P['posteam']=P.posteam.fillna(pd.Series([t.get((s,w,p)) for s,w,p in zip(P.season,P.week,P.pid)],index=P.index));P=P[P.posteam.notna()]
    u=L.merge(P.drop(columns=['season','week','posteam','defteam']).assign(played=True),on=['game_id','pid'],how='left')
    m=P.merge(L[['game_id','pid']],on=['game_id','pid'],how='left',indicator=True);m=m[m._merge=='left_only'].drop(columns='_merge');m['pos']=m.pid.map(pp.pos);m['player']=m.pid.map(pp.player);m['draft_number']=m.pid.map(pp.draft_number);m['entry_year']=m.pid.map(pp.entry_year);m['live']=False;m['played']=True
    m['defteam']=[meta.get((g,q)) for g,q in zip(m.game_id,m.posteam)];u=pd.concat([u,m[m.pos.notna()&m.defteam.notna()]]);u['played']=u.played.eq(True);return u.drop_duplicates(['game_id','pid']).reset_index(drop=True)
def features(u,v,G):
    u=u.copy();u.loc[u.played,v]=u.loc[u.played,v].fillna(0);u.loc[~u.played,v+['snap']]=np.nan
    u['ord']=u.season*100+u.week;u=u.sort_values(['ord','game_id','posteam','pid']).reset_index(drop=True);kk=[u.game_id,u.posteam]
    T=u.groupby(['game_id','posteam'])[['tgt','car','ay','trz','crz','cgl','tgl','tez']].transform('sum')
    for a in T: u['s_'+a]=np.where(u.played,np.where(T[a]>0,u[a]/T[a].replace(0,np.nan),0),np.nan)
    u['tdw']=u.rectd+u.rutd;g=u.groupby('pid',sort=False)
    base=['tgt','rec','recy','car','ruy','s_tgt','s_car','s_ay','s_trz','s_crz','s_cgl','s_tgl','s_tez','snap','tdw','att','pay','patd','int_','cmp']
    for hl,n in((3,'f'),(12,'l')):
        e=g[base].transform(lambda s:s.ewm(halflife=hl,ignore_na=True).mean().shift(1));e.columns=[f'{n}_{c}' for c in base];u=pd.concat([u,e],axis=1)
    g=u.groupby('pid',sort=False);u['pl_']=u.played.astype(int);u['exp']=g.pl_.cumsum()-u.pl_
    tot=g[['tgt','recy','car','ruy','rec']].transform(lambda s:s.fillna(0).shift(1).rolling(24,min_periods=1).sum())
    u['ypt']=(tot.recy+7.3*25)/(tot.tgt+25);u['ypc']=(tot.ruy+4.2*50)/(tot.car+50);u['ctch']=(tot.rec+.66*25)/(tot.tgt+25)
    lo=u.ord.where(u.played);u['lo']=lo;u['stale']=(u.ord-g['lo'].transform(lambda s:s.ffill().shift(1)) if False else u.ord-u.groupby('pid',sort=False).lo.transform(lambda s:s.ffill().shift(1))).clip(0,120).fillna(130)
    u['draft']=u.draft_number.fillna(270);u['yrs']=u.season-u.entry_year
    l4=u.f_snap.fillna(0);u['use']=u.live&((l4>=.12)|((u.exp<=2)&(u.draft<=130))|((u.pos=='QB')))
    qid=np.where(u.game_id.map(G.home_team)==u.posteam,u.game_id.map(G.home_qb_id),u.game_id.map(G.away_qb_id));u['isqb']=(u.pid==qid)*1;u.loc[(u.pos=='QB')&(u.isqb==0),'use']=False;u.loc[u.isqb==1,'use']=True
    U=u.use.astype(float)
    for a in('s_tgt','s_car','s_crz','s_cgl','s_trz','s_tez','s_tgl'):
        for n in('f','l'):
            c=f'{n}_{a}';ss=(u[c].fillna(0)*U).groupby(kk).transform('sum');u['n'+c]=u[c].fillna(0)/ss.clip(lower=.35)
            if a in('s_tgt','s_car'): u['act_'+c]=ss
    kp=kk+[u.pos]
    u['rk_t']=(u.f_s_tgt.fillna(0)*U).groupby(kk).rank(ascending=False,method='min');u['rk_c']=(u.f_s_car.fillna(0)*U).groupby(kk).rank(ascending=False,method='min');u['rk_p']=(u.f_snap.fillna(0)*U).groupby(kp).rank(ascending=False,method='min');u['npos']=U.groupby(kp).transform('sum')
    t=u[u.played].groupby(['game_id','posteam','defteam','ord'])[['att','pay','car','ruy','tgt','patd','rutd','rectd']].sum(min_count=1).reset_index()
    allg=u[['game_id','posteam','defteam','ord']].drop_duplicates(['game_id','posteam']);t=allg.merge(t.drop(columns=['defteam','ord']),on=['game_id','posteam'],how='left').sort_values('ord')
    ew=lambda c,by,hl:t.groupby(by)[c].transform(lambda s:s.ewm(halflife=hl,ignore_na=True).mean().shift(1))
    for c in('att','car','pay','ruy'): t['tm_'+c]=ew(c,'posteam',5);t['op_'+c]=ew(c,'defteam',6)
    for q in('RB','WR','TE'):
        z=u[u.played&(u.pos==q)].groupby(['game_id','posteam']).agg(zy=('recy','sum'),zt=('tdw','sum')).reset_index();t=t.merge(z,on=['game_id','posteam'],how='left');t['opp_'+q]=ew('zy','defteam',8);t['opt_'+q]=ew('zt','defteam',8);t=t.drop(columns=['zy','zt'])
    u=u.merge(t[['game_id','posteam']+[c for c in t.columns if c[:3] in('tm_','op_','opp','opt')]],on=['game_id','posteam'],how='left')
    for a,b in(('opp_pos','opp_'),('opt_pos','opt_')): u[a]=np.select([u.pos=='RB',u.pos=='WR',u.pos=='TE'],[u[b+'RB'],u[b+'WR'],u[b+'TE']],np.nan)
    m=u.game_id.map(G.home_team)==u.posteam;sp=u.game_id.map(G.spread_line);to=u.game_id.map(G.total_line)
    u['home']=m*1;u['spr']=np.where(m,sp,-sp);u['tot']=to;u['imp']=to/2+u.spr/2
    u['qbr']=np.where(m,u.game_id.map(G.rh),u.game_id.map(G.ra));u['oqbr']=np.where(m,u.game_id.map(G.ra),u.game_id.map(G.rh));u['qch']=np.where(m,u.game_id.map(G.qbchs_h),u.game_id.map(G.qbchs_a));u['wind']=u.game_id.map(G.wind2);u['dome']=u.game_id.map(G.dome2);u['posn']=u.pos.map({'QB':0,'RB':1,'WR':2,'TE':3});return u
FS={k:list(v) for k,v in FS0.items()}
NEW=['draft','yrs','rk_p','npos','qch']
def tuned(t):
    m=_model(t)
    if t in('ruy','atd'): m.set_params(n_estimators=220,num_leaves=8,min_child_samples=200,colsample_bytree=.4)
    if t in('recy','rec'): m.set_params(n_estimators=600,learning_rate=.015)
    return m
def fit_predict(u,season,targets,FS_=None,years=2019,upto=None,seeds=(7,)):
    FS_=FS_ or FS2;u['atd']=np.where(u.played,(u.tdw>0)*1.,np.nan)
    for t in targets:
        if 'p_'+t not in u: u['p_'+t]=np.nan
        k=mask(u,t)&u.use&u.tot.notna();past=(u.season<season) if upto is None else (u.season*100+u.week<upto);tr=u[k&past&(u.season>=years)&u.played&u[t].notna()];te=u.index[k&(u.season==season)] if upto is None else u.index[k&(u.season*100+u.week==upto)]
        P=0
        for sd in seeds:
            m=tuned(t).set_params(random_state=sd).fit(tr[FS_[t]],tr[t].clip(lower=0));X=u.loc[te,FS_[t]];P=P+(m.predict_proba(X)[:,1] if t=='atd' else m.predict(X).clip(0))
        u.loc[te,'p_'+t]=P/len(seeds)
    return u
FS2={k:v+[c for c in NEW if c not in v]+(['opt_pos'] if k=='atd' else []) for k,v in FS.items()}
