"""Step 4: player projections. One row per active skill player per game; history only from earlier games."""
import pandas as pd,numpy as np,os,sys
import lightgbm as lgb
from ratings import D,load
YRS=range(2018,2027)
PC=['game_id','season','week','posteam','defteam','pass','rush','pass_attempt','complete_pass','sack','qb_scramble','rusher_player_id','receiver_player_id','passer_player_id','receiving_yards','rushing_yards','passing_yards','pass_touchdown','rush_touchdown','air_yards','yardline_100','two_point_attempt','qb_kneel','interception','td_player_id','play_type']
fix={'SD':'LAC','OAK':'LV','STL':'LA'}
def box():
    R=[];TM=[]
    for y in YRS:
        p=pd.read_parquet(f'{D}/pbp_{y}.parquet',columns=PC);p=p[(p.two_point_attempt!=1)&p.posteam.notna()&p.play_type.isin(['pass','run','qb_kneel'])]
        k=['game_id','season','week','posteam','defteam']
        t=p[(p.pass_attempt==1)&(p.sack!=1)&p.receiver_player_id.notna()].assign(rz=lambda d:(d.yardline_100<=20)*1.,gl=lambda d:(d.yardline_100<=10)*1.,ez=lambda d:(d.air_yards>=d.yardline_100)*1.)
        a=t.groupby(k+['receiver_player_id']).agg(tgt=('pass_attempt','sum'),rec=('complete_pass','sum'),recy=('receiving_yards','sum'),ay=('air_yards','sum'),trz=('rz','sum'),tgl=('gl','sum'),tez=('ez','sum'),rectd=('pass_touchdown','sum')).reset_index().rename(columns={'receiver_player_id':'pid'})
        r=p[p.rusher_player_id.notna()].assign(rz=lambda d:(d.yardline_100<=20)*1.,gl=lambda d:(d.yardline_100<=5)*1.,des=lambda d:((d.qb_kneel!=1))*1.)
        b=r.groupby(k+['rusher_player_id']).agg(car=('des','sum'),ruy=('rushing_yards','sum'),crz=('rz','sum'),cgl=('gl','sum'),rutd=('rush_touchdown','sum')).reset_index().rename(columns={'rusher_player_id':'pid'})
        q=p[(p.pass_attempt==1)&(p.sack!=1)&p.passer_player_id.notna()];c=q.groupby(k+['passer_player_id']).agg(att=('pass_attempt','sum'),cmp=('complete_pass','sum'),pay=('passing_yards','sum'),patd=('pass_touchdown','sum'),int_=('interception','sum')).reset_index().rename(columns={'passer_player_id':'pid'})
        R.append(a.merge(b,on=k+['pid'],how='outer').merge(c,on=k+['pid'],how='outer'))
    x=pd.concat(R);v=[c for c in x.columns if c not in('game_id','season','week','posteam','defteam','pid')];x[v]=x[v].fillna(0)
    for c in('posteam','defteam'): x[c]=x[c].replace(fix)
    return x,v
def universe(x,extra=None):
    pl=pd.read_parquet(f'{D}/players.parquet');m=pl[pl.pfr_id.notna()].drop_duplicates('pfr_id').set_index('pfr_id');S=[]
    for y in YRS:
        s=pd.read_parquet(f'{D}/snap_counts_{y}.parquet');s=s[(s.offense_snaps>0)&s.position.isin(['QB','RB','WR','TE','FB','HB'])];S.append(s[['game_id','season','week','team','opponent','pfr_player_id','position','offense_pct','player']])
    s=pd.concat(S);s['pid']=s.pfr_player_id.map(m.gsis_id);s['posteam']=s.team.replace(fix);s['defteam']=s.opponent.replace(fix)
    s['snap']=s.offense_pct;s['pos']=s.position.replace({'FB':'RB','HB':'RB'})
    s=s[s.pid.notna()][['game_id','season','week','posteam','defteam','pid','pos','snap','player']]
    if extra is not None: s=pd.concat([s,extra[s.columns]])
    pos=pl.drop_duplicates('gsis_id').set_index('gsis_id').position
    u=s.merge(x.drop(columns=['posteam','defteam','season','week']),on=['game_id','pid'],how='left')
    # keep players who produced but have no snap row (id mismatch)
    miss=x.merge(s[['game_id','pid']],on=['game_id','pid'],how='left',indicator=True);miss=miss[miss._merge=='left_only'].drop(columns='_merge')
    miss['pos']=miss.pid.map(pos).replace({'FB':'RB','HB':'RB'});miss=miss[miss.pos.isin(['QB','RB','WR','TE'])];miss['snap']=np.nan;miss['player']=miss.pid.map(pl.drop_duplicates('gsis_id').set_index('gsis_id').display_name)
    return pd.concat([u,miss]).drop_duplicates(['game_id','pid'])
def features(u,v,G):
    u=u.copy();fut=u.game_id.isin(G.index[G.result.isna()]);u.loc[~fut,v]=u.loc[~fut,v].fillna(0)
    u['ord']=u.season*100+u.week;u=u.sort_values(['ord','game_id','posteam']);fut=u.game_id.isin(G.index[G.result.isna()])
    T=u.groupby(['game_id','posteam'])[['tgt','car','ay','trz','crz','cgl','tgl','tez','att','recy','ruy']].transform('sum')
    for a in('tgt','car','ay','trz','crz','cgl','tgl','tez'): u['s_'+a]=np.where(T[a]>0,u[a]/T[a].replace(0,np.nan),np.where(fut,np.nan,0))
    u['tdw']=u.rectd+u.rutd
    g=u.groupby('pid',sort=False)
    base=['tgt','rec','recy','car','ruy','s_tgt','s_car','s_ay','s_trz','s_crz','s_cgl','s_tgl','s_tez','snap','tdw','att','pay','patd','int_','cmp']
    for hl,n in((3,'f'),(12,'l')):
        e=g[base].transform(lambda s:s.shift(1).ewm(halflife=hl,ignore_na=True).mean());e.columns=[f'{n}_{c}' for c in base];u=pd.concat([u,e],axis=1)
    u['exp']=g.cumcount()
    tot=g[['tgt','recy','car','ruy','rec']].transform(lambda s:s.shift(1).rolling(24,min_periods=1).sum())
    u['ypt']=(tot.recy+7.3*25)/(tot.tgt+25);u['ypc']=(tot.ruy+4.2*50)/(tot.car+50);u['ctch']=(tot.rec+.66*25)/(tot.tgt+25)
    u['lastord']=g.ord.shift(1);u['stale']=((u.ord-u.lastord).clip(0,120)).fillna(130)
    # who is active: my share relative to everyone active today
    for a in('s_tgt','s_car','s_crz','s_cgl','s_trz','s_tez','s_tgl'):
        for n in('f','l'):
            c=f'{n}_{a}';ss=u[c].fillna(0).groupby([u.game_id,u.posteam]).transform('sum');u['n'+c]=u[c].fillna(0)/ss.clip(lower=.35)
            if a in('s_tgt','s_car'): u['act_'+c]=ss
    u['rk_t']=u.f_s_tgt.fillna(0).groupby([u.game_id,u.posteam]).rank(ascending=False);u['rk_c']=u.f_s_car.fillna(0).groupby([u.game_id,u.posteam,]).rank(ascending=False)
    # team & opponent volume
    t=u.groupby(['game_id','posteam','defteam','ord'])[['att','pay','car','ruy','tgt','patd','rutd']].sum(min_count=1).reset_index().sort_values('ord')
    for c in('att','car','pay','ruy'):
        t['tm_'+c]=t.groupby('posteam')[c].transform(lambda s:s.shift(1).ewm(halflife=5).mean());t['op_'+c]=t.groupby('defteam')[c].transform(lambda s:s.shift(1).ewm(halflife=6).mean())
    for P in('RB','WR','TE'):
        z=u[u.pos==P].groupby(['game_id','posteam']).recy.sum(min_count=1).rename('z').reset_index();t=t.merge(z,on=['game_id','posteam'],how='left');t['opp_'+P]=t.groupby('defteam').z.transform(lambda s:s.shift(1).ewm(halflife=8).mean());t=t.drop(columns='z')
    u=u.merge(t[['game_id','posteam']+[c for c in t.columns if c[:3] in('tm_','op_','opp')]],on=['game_id','posteam'],how='left')
    u['opp_pos']=np.select([u.pos=='RB',u.pos=='WR',u.pos=='TE'],[u.opp_RB,u.opp_WR,u.opp_TE],np.nan)
    m=u.game_id.map(G.home_team)==u.posteam;sp=u.game_id.map(G.spread_line);to=u.game_id.map(G.total_line)
    u['home']=m*1;u['spr']=np.where(m,sp,-sp);u['tot']=to;u['imp']=to/2+u.spr/2
    u['qbr']=np.where(m,u.game_id.map(G.rh),u.game_id.map(G.ra));u['oqbr']=np.where(m,u.game_id.map(G.ra),u.game_id.map(G.rh));u['wind']=u.game_id.map(G.windx);u['dome']=u.game_id.map(G.dome)
    qid=np.where(m,u.game_id.map(G.home_qb_id),u.game_id.map(G.away_qb_id));u['isqb']=(u.pid==qid)*1
    u['posn']=u.pos.map({'QB':0,'RB':1,'WR':2,'TE':3})
    return u
CTX=['home','spr','tot','imp','qbr','wind','dome','posn','exp','stale','f_snap','l_snap']
FS={'recy':CTX+['f_tgt','l_tgt','f_recy','l_recy','f_s_tgt','l_s_tgt','nf_s_tgt','nl_s_tgt','f_s_ay','l_s_ay','ypt','ctch','rk_t','act_f_s_tgt','act_l_s_tgt','tm_att','op_att','op_pay','opp_pos','f_rec','l_rec'],
    'ruy':CTX+['f_car','l_car','f_ruy','l_ruy','f_s_car','l_s_car','nf_s_car','nl_s_car','ypc','rk_c','act_f_s_car','act_l_s_car','tm_car','op_car','op_ruy','isqb'],
    'atd':CTX+['nf_s_tgt','nl_s_tgt','nf_s_car','nl_s_car','nf_s_crz','nl_s_crz','nf_s_cgl','nl_s_cgl','nf_s_trz','nl_s_trz','nf_s_tez','nl_s_tez','nl_s_tgl','l_tdw','f_tdw','isqb','rk_t','rk_c'],
    'pay':['home','spr','tot','imp','qbr','oqbr','wind','dome','exp','f_att','l_att','f_pay','l_pay','l_patd','l_cmp','tm_att','op_att','op_pay','tm_pay','act_f_s_tgt']}
FS['rec']=FS['recy'];FS['patd']=FS['pay']
def model(t):
    p=dict(n_estimators=350,learning_rate=.03,num_leaves=15,min_child_samples=120,subsample=.8,subsample_freq=1,colsample_bytree=.6,reg_lambda=10,verbose=-1,n_jobs=2,random_state=7)
    if t=='atd': return lgb.LGBMClassifier(**p)
    if t in('pay','patd'): return lgb.LGBMRegressor(**{**p,'n_estimators':160,'num_leaves':7,'min_child_samples':60})
    return lgb.LGBMRegressor(objective='tweedie',tweedie_variance_power=1.2,**p)
def mask(u,t):
    if t in('pay','patd'): return (u.isqb==1)&(u.pos=='QB')
    if t in('recy','rec'): return u.pos.isin(['RB','WR','TE'])
    if t=='ruy': return u.pos.isin(['RB','QB'])&((u.pos!='QB')|(u.isqb==1))
    return u.pos.isin(['RB','WR','TE'])|(u.isqb==1)
def train_predict(u,seasons,targets=('recy','rec','ruy','pay','patd','atd')):
    u['atd']=np.where(u.tdw.isna(),np.nan,(u.tdw>0)*1.)
    for t in targets:
        u['p_'+t]=np.nan;k=mask(u,t)
        for s in seasons:
            tr=u[k&(u.season<s)&(u.season>=2019)&u[t].notna()&u.tot.notna()] if s!='now' else u[k&(u.season>=2019)&u[t].notna()&u.tot.notna()]
            te=u.index[k&(u.season==s)] if s!='now' else u.index[k&u[t].isna()]
            m=model(t).fit(tr[FS[t]],tr[t].clip(lower=0));X=u.loc[te,FS[t]];u.loc[te,'p_'+t]=m.predict_proba(X)[:,1] if t=='atd' else m.predict(X).clip(0)
    return u
