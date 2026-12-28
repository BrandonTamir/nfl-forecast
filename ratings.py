"""Step 2: walk-forward ratings. Every number for a game uses only games played BEFORE that week."""
import pandas as pd, numpy as np, os
D=os.environ.get('NFL_DATA',os.path.join(os.path.dirname(os.path.abspath(__file__)),'data'))
TEAMS=None
def load():
    g=pd.read_csv(f'{D}/games.csv',low_memory=False); g=g[g.season>=2015].copy()
    fix={'SD':'LAC','OAK':'LV','STL':'LA'}
    for c in('home_team','away_team'): g[c]=g[c].replace(fix)
    tg=pd.read_parquet(f'{D}/tg.parquet'); q=pd.read_parquet(f'{D}/qbg.parquet')
    for d in(tg,q):
        for c in('posteam','defteam'): d[c]=d[c].replace(fix)
    return g,tg,q
def tindex(season,week,off_gap): return (season-2015)*(22+off_gap)+week      # weeks on one clock; off_gap = extra "weeks" of decay per offseason
def ridge_od(o,d,h,y,w,lam,n):
    """y = mu + off[o] - def[d] + hfa*h ; ridge toward average"""
    m=len(y);X=np.zeros((m,2*n+2));r=np.arange(m)
    X[r,o]=1;X[r,n+d]=-1;X[:,2*n]=h;X[:,2*n+1]=1
    A=(X*w[:,None]).T@X;A[np.arange(2*n),np.arange(2*n)]+=lam;A[2*n,2*n]+=4;A[2*n+1,2*n+1]+=1e-6
    b=np.linalg.solve(A,(X*w[:,None]).T@y);return b[:n],b[n:2*n],b[2*n],b[2*n+1]
def ridge_net(hm,aw,hf,y,w,lam,n):
    m=len(y);X=np.zeros((m,n+1));r=np.arange(m);X[r,hm]=1;X[r,aw]-=1;X[:,n]=hf
    A=(X*w[:,None]).T@X;A[np.arange(n),np.arange(n)]+=lam;A[n,n]+=1e-3
    b=np.linalg.solve(A,(X*w[:,None]).T@y);return b[:n],b[n]
CFG=dict(hl_epa=9.,gap_epa=8.,lam_epa=3.,hl_pts=9.,gap_pts=8.,lam_pts=3.,hl_mkt=3.5,gap_mkt=5.,lam_mkt=.35,qb_hl=22.,qb_gap=6.,qb_prior=260.,b_qb=30.,b_qbt=15.,hl_mq=5.,gap_mq=6.,lam_mq=.35,hl_mt=6.)
def build(cfg=CFG,start=2016,verbose=False,qb_override=None,stats=('epa','pepa','repa','sr','ed')):
    g,tg,q=load();c={**CFG,**(cfg or {})}
    T=sorted(set(g.home_team)|set(g.away_team));ix={t:i for i,t in enumerate(T)};n=len(T)
    meta=g.set_index('game_id')[['home_team','location']]
    tg=tg[tg.game_id.isin(meta.index)].copy();tg['h']=np.where(tg.game_id.map(meta.location)=='Neutral',0,np.where(tg.posteam==tg.game_id.map(meta.home_team),1,-1))
    tg['o']=tg.posteam.map(ix);tg['d']=tg.defteam.map(ix)
    g['H']=g.home_team.map(ix);g['A']=g.away_team.map(ix);g['hf']=(g.location!='Neutral').astype(int)
    # ---- QB ratings: decayed EPA per dropback, shrunk to a replacement-ish prior
    q=q.copy()
    lg=q.groupby('season').apply(lambda d:d.epa.sum()/d.db.sum(),include_groups=False)
    lgprev=lg.shift(1).fillna(lg.iloc[0])
    rows=[]
    played=g[g.home_score.notna()]
    keys=g[['season','week']].drop_duplicates().sort_values(['season','week']).values
    for s,w in keys:
        if s<start: continue
        up=g[(g.season==s)&(g.week==w)]
        out=up[['game_id','season','week']].copy()
        # team efficiency
        now=tindex(s,w,c['gap_epa']);past=tg[(tg.season<s)&(tg.season>=s-3)|((tg.season==s)&(tg.week<w))]
        age=now-tindex(past.season.values,past.week.values,c['gap_epa']);wt=.5**(age/c['hl_epa'])*(past.plays.values/62)
        o,d,h=past.o.values,past.d.values,past.h.values
        for st in stats:
            y=past[st].fillna(past[st].mean()).values
            O,DE,hh,mu=ridge_od(o,d,h,y,wt,c['lam_epa'],n)
            out[st+'_d']=(O[up.H]+DE[up.H])-(O[up.A]+DE[up.A]); out[st+'_s']=O[up.H]-DE[up.H]+O[up.A]-DE[up.A]
            out[st+'_mu']=mu
        O,DE,_,mu=ridge_od(o,d,h,past.plays.values.astype(float),.5**(age/c['hl_epa']),c['lam_epa'],n);out['plays_s']=O[up.H]-DE[up.H]+O[up.A]-DE[up.A]
        O,DE,_,mu=ridge_od(o,d,h,past.st.values,.5**(age/c['hl_epa']),c['lam_epa']*3,n);out['st_d']=(O+DE)[up.H]-(O+DE)[up.A]
        # points and market ratings
        pg=played[(played.season<s)&(played.season>=s-3)|((played.season==s)&(played.week<w))]
        now=tindex(s,w,c['gap_pts']);age=now-tindex(pg.season.values,pg.week.values,c['gap_pts']);wt=.5**(age/c['hl_pts'])
        R,hf=ridge_net(pg.H.values,pg.A.values,pg.hf.values,pg.result.clip(-24,24).values.astype(float),wt,c['lam_pts'],n);out['pts_d']=R[up.H]-R[up.A]
        oo=np.r_[pg.H.values,pg.A.values];dd=np.r_[pg.A.values,pg.H.values];hh=np.r_[pg.hf.values,-pg.hf.values]
        O,DE,_,mu=ridge_od(oo,dd,hh,np.r_[pg.home_score.values,pg.away_score.values].astype(float),np.r_[wt,wt],c['lam_pts'],n);out['pts_s']=O[up.H]-DE[up.H]+O[up.A]-DE[up.A];out['pts_mu']=2*mu
        mk=pg[pg.spread_line.notna()];now=tindex(s,w,c['gap_mkt']);age=now-tindex(mk.season.values,mk.week.values,c['gap_mkt']);wt=.5**(age/c['hl_mkt'])
        R,hfm=ridge_net(mk.H.values,mk.A.values,mk.hf.values,mk.spread_line.values.astype(float),wt,c['lam_mkt'],n);out['mkt_d']=R[up.H]-R[up.A]+hfm*up.hf.values
        n2=len(mk);X=np.zeros((n2,n+1));r=np.arange(n2);X[r,mk.H.values]=1;X[r,mk.A.values]+=1;X[:,n]=1
        A=(X*wt[:,None]).T@X;A[np.arange(n),np.arange(n)]+=c['lam_mkt']*2;b=np.linalg.solve(A,(X*wt[:,None]).T@mk.total_line.values);out['mkt_s']=b[up.H]+b[up.A]+b[n]
        # QB: this week's starter vs the QBs behind the team's recent games
        qp=q[(q.season<s)&(q.season>=s-5)|((q.season==s)&(q.week<w))];now=tindex(s,w,c['qb_gap']);aq=now-tindex(qp.season.values,qp.week.values,c['qb_gap']);wq=.5**(aq/c['qb_hl'])
        base=lg[s-1] if s-1 in lg.index else lg.iloc[0]
        z=pd.DataFrame({'id':qp.id.values,'e':(qp.epa.values-base*qp.db.values)*wq,'n':qp.db.values*wq,'cp':(qp.cpoe.values/100)*wq,'nc':qp.n_cp.values*wq}).groupby('id').sum()
        prior=-0.09     # unknown / little-used QBs play about 0.09 EPA per dropback below average
        rt=(z.e+.0*z.cp+prior*c['qb_prior'])/(z.n+c['qb_prior']);cp=z.cp/(z.nc+c['qb_prior'])
        qs=q[(q.season==s)&(q.week<w)|(q.season==s-1)];aq=tindex(s,w,c['gap_epa'])-tindex(qs.season.values,qs.week.values,c['gap_epa'])
        tq=pd.DataFrame({'t':qs.posteam.values,'r':qs.id.map(rt).fillna(prior).values,'c':qs.id.map(cp).fillna(-.01).values,'w':qs.db.values*.5**(aq/c['hl_epa'])})
        tm=tq.groupby('t').apply(lambda d:np.average(d.r,weights=d.w),include_groups=False)
        tqs=pd.DataFrame({'t':qs.posteam.values,'r':qs.id.map(rt).fillna(prior).values,'w':qs.db.values*.5**((tindex(s,w,c['gap_mkt'])-tindex(qs.season.values,qs.week.values,c['gap_mkt']))/c['hl_mkt'])}).groupby('t').apply(lambda d:np.average(d.r,weights=d.w),include_groups=False)
        hq=up.home_qb_id.copy();aq_=up.away_qb_id.copy()
        if qb_override:
            hq=pd.Series([qb_override.get((s,w,t),i) for t,i in zip(up.home_team,hq)],index=up.index);aq_=pd.Series([qb_override.get((s,w,t),i) for t,i in zip(up.away_team,aq_)],index=up.index)
        rh=hq.map(rt).fillna(prior).values;ra=aq_.map(rt).fillna(prior).values
        out['qb_d']=rh-ra;out['qbc_d']=hq.map(cp).fillna(-.01).values-aq_.map(cp).fillna(-.01).values
        out['qbchg_h']=rh-up.home_team.map(tm).values;out['qbchg_a']=ra-up.away_team.map(tm).values
        out['qbchs_h']=rh-up.home_team.map(tqs).values;out['qbchs_a']=ra-up.away_team.map(tqs).values
        out['rh']=rh;out['ra']=ra
        # line ratings with each past game's QB effect taken out, then today's QBs put back in
        qh=mk.home_qb_id.map(rt).fillna(prior).values;qa=mk.away_qb_id.map(rt).fillna(prior).values;now=tindex(s,w,c['gap_mq']);age=now-tindex(mk.season.values,mk.week.values,c['gap_mq']);wt=.5**(age/c['hl_mq'])
        R,hfm=ridge_net(mk.H.values,mk.A.values,mk.hf.values,mk.spread_line.values-c['b_qb']*(qh-qa),wt,c['lam_mq'],n);out['mq_d']=R[up.H]-R[up.A]+hfm*up.hf.values+c['b_qb']*(rh-ra)
        wt=.5**(age/c['hl_mt']);A=(X*wt[:,None]).T@X;A[np.arange(n),np.arange(n)]+=c['lam_mq']*2;b=np.linalg.solve(A,(X*wt[:,None]).T@(mk.total_line.values-c['b_qbt']*(qh+qa)));out['mq_s']=b[up.H]+b[up.A]+b[n]+c['b_qbt']*(rh+ra)
        rows.append(out)
    F=pd.concat(rows);F=F.merge(g.drop(columns=['season','week']),on='game_id')
    F['qbchg_d']=F.qbchg_h-F.qbchg_a;F['qbchg_s']=F.qbchg_h+F.qbchg_a;F['qbchs_d']=F.qbchs_h-F.qbchs_a;F['qbchs_s']=F.qbchs_h+F.qbchs_a
    F['rest_d']=(F.home_rest.clip(4,14)-F.away_rest.clip(4,14)).clip(-7,7);F['bye_d']=(F.home_rest>=13).astype(int)-(F.away_rest>=13).astype(int);F['short_d']=(F.home_rest<=5).astype(int)-(F.away_rest<=5).astype(int)
    F['dome']=F.roof.isin(['dome','closed']).astype(int);F['playoff']=(F.game_type!='REG').astype(int)
    F['windx']=np.where(F.dome==1,0,F.wind.fillna(8).clip(0,30));F['windx']=(F.windx-8).clip(0,None)*(F.dome==0);F['cold']=np.where(F.dome==1,0,(35-F.temp.fillna(60)).clip(0,40))
    # public 538-style QB Elo (nfeloqb), pre-game values only
    e=pd.read_csv(f'{D}/qb_elos.csv',low_memory=False);e=e[e.season>=2016];m={'OAK':'LV','WSH':'WAS','LAR':'LA','SD':'LAC','STL':'LA'}
    e['t1']=e.team1.replace(m);e['t2']=e.team2.replace(m)
    a=pd.concat([e[['season','date','t1','t2','qbelo1_pre','qbelo2_pre','qb1_adj','qb2_adj','qbelo_prob1']],e[['season','date','t2','t1','qbelo2_pre','qbelo1_pre','qb2_adj','qb1_adj','qbelo_prob2']].set_axis(['season','date','t1','t2','qbelo1_pre','qbelo2_pre','qb1_adj','qb2_adj','qbelo_prob1'],axis=1)])
    a['elo_d']=(a.qbelo1_pre-a.qbelo2_pre)/25;a['eloqb_d']=(a.qb1_adj-a.qb2_adj)/25
    F=F.merge(a[['date','t1','t2','elo_d','eloqb_d','qbelo_prob1']],left_on=['gameday','home_team','away_team'],right_on=['date','t1','t2'],how='left').drop(columns=['date','t1','t2'])
    return F
if __name__=='__main__':
    import time;t=time.time();F=build();F.to_parquet(f'{D}/feat.parquet');print(len(F),time.time()-t);print(F.isna().sum()[lambda x:x>0])
    r=F[F.result.notna()&(F.season>=2017)]
    print(r[['epa_d','pepa_d','repa_d','sr_d','ed_d','pts_d','mkt_d','qb_d','qbc_d','qbchg_d','qbchs_d','rest_d','bye_d','st_d','elo_d','eloqb_d','spread_line']].corrwith(r.result))
    print(r[['epa_s','pepa_s','repa_s','sr_s','pts_s','mkt_s','plays_s','qbchg_s','windx','cold','dome','total_line']].corrwith(r.total))
