"""Writes one matchup file per game for CLAUDENFLdraft5.py: team stats to date, projected numbers to aim for, and sportsbook lines."""
import os,json,numpy as np,pandas as pd
from ratings import D
fix={'SD':'LAC','OAK':'LV','STL':'LA'}
def plays(y):
    c=['game_id','season','week','posteam','defteam','play_type','pass_attempt','complete_pass','sack','interception','passing_yards','rushing_yards','rush_attempt','qb_scramble','qb_kneel','qb_spike','qb_dropback','two_point_attempt','down','third_down_converted','passer_player_id','rusher_player_id']
    p=pd.read_parquet(f'{D}/pbp_{y}.parquet',columns=c);p=p[p.posteam.notna()&(p.two_point_attempt!=1)&(p.qb_kneel!=1)&(p.qb_spike!=1)&p.play_type.isin(['pass','run'])]
    for k in('posteam','defteam'): p[k]=p[k].replace(fix)
    return p
def agg(p,by):
    a=p[(p.pass_attempt==1)&(p.sack!=1)];r=p[p.rush_attempt==1];t=p[p.down==3]
    return pd.DataFrame({'att':a.groupby(by).size(),'cmp':a.groupby(by).complete_pass.sum(),'yds':a.groupby(by).passing_yards.sum(),'int':a.groupby(by).interception.sum(),'sk':p[p.sack==1].groupby(by).size(),'car':r.groupby(by).size(),'ry':r.groupby(by).rushing_yards.sum(),'db':p[p.qb_dropback==1].groupby(by).size(),'n':p.groupby(by).size(),'t3':t.groupby(by).size(),'c3':t.groupby(by).third_down_converted.sum()}).fillna(0)
def qbs(p):
    q=p[p.qb_dropback==1].copy();q['id']=q.passer_player_id.fillna(q.rusher_player_id);a=q[(q.pass_attempt==1)&(q.sack!=1)];g=q.groupby('id');d=p[(p.rush_attempt==1)&(p.qb_scramble!=1)].groupby('rusher_player_id').agg(dc=('rushing_yards','size'),dy=('rushing_yards','sum'))
    o=pd.DataFrame({'att':a.groupby('id').size(),'cmp':a.groupby('id').complete_pass.sum(),'yds':a.groupby('id').passing_yards.sum(),'int':a.groupby('id').interception.sum(),'sk':g.sack.sum(),'db':g.size(),'sc':g.qb_scramble.sum(),'sy':q[q.qb_scramble==1].groupby('id').rushing_yards.sum()}).join(d).fillna(0);o['as']=o.att+o.sk;return o
class Inputs:
    def __init__(s,y,w):
        p=plays(y);p=p[p.week<w];q=plays(y-1);u=p if p.week.nunique()>=2 else q;x=agg(u.assign(z=1),'z').iloc[0]
        s.lg=dict(comp=x.cmp/x.att,ypa=x.yds/x.att,sack=x.sk/(x.att+x.sk),intr=x['int']/x.att,ypc_rush=x.ry/x.car,third_down=x.c3/x.t3,pass_rate=x.db/x.n);s.O=agg(p,'posteam');s.Df=agg(p,'defteam');s.Q=qbs(p) if len(p) else qbs(q).iloc[:0];s.P=qbs(q)
    def team(s,t,qid,qname,tg):
        lg=s.lg;z=pd.Series(0.,index=['att','cmp','yds','int','sk','db','sc','sy','dc','dy','as']);q=s.Q.loc[qid] if qid in s.Q.index else z;pq=s.P.loc[qid] if qid in s.P.index else z;R=lambda v:round(float(v),4)
        def V(a,b,l,k=150):
            pr=(pq[a]+l*k)/(pq[b]+k);return dict(value=R(q[a]/q[b]) if q[b]>0 else R(pr),n=int(q[b]),prior=R(pr))
        S=lambda a,b,d:dict(value=R(d[a]/d[b]),n=int(d[b]))
        off=dict(qb=qname,comp=V('cmp','att',lg['comp']),ypa=V('yds','att',lg['ypa']),sack_rate=V('sk','as',lg['sack']),int_rate=V('int','att',lg['intr']),scramble_rate=R((q.sc+pq.sc+4.5)/(q.db+pq.db+100)),scramble_ypc=R((q.sy+pq.sy+97.5)/(q.sc+pq.sc+15)))
        if t in s.O.index: o=s.O.loc[t];off.update(ypc_rush=S('ry','car',o),pass_rate=R((o.db+lg['pass_rate']*150)/(o.n+150)),third_down=S('c3','t3',o))
        else: off.update(ypc_rush=lg['ypc_rush'],pass_rate=lg['pass_rate'])
        if t in s.Df.index:
            d=s.Df.loc[t].copy();d['as']=d.att+d.sk;dfn=dict(comp_allowed=S('cmp','att',d),ypa_allowed=S('yds','att',d),sack_rate=S('sk','as',d),int_rate=S('int','att',d),ypc_allowed=S('ry','car',d),third_down_allowed=S('c3','t3',d))
        else: dfn=dict(comp_allowed=lg['comp'],ypa_allowed=lg['ypa'],sack_rate=lg['sack'],int_rate=lg['intr'],ypc_allowed=lg['ypc_rush'])
        g=max(1.,(q.db+pq.db)/33);qc=min(8.,(q.dc+pq.dc)/g) if q.dc+pq.dc>0 else 1.2;rx=[dict(name=p['name'],targets=R(p['rec']/p['ctch']),catch_rate=p['ctch'],ypr=R(p['recy']/p['rec'])) for p in tg['players'] if p['recy']>.8 and p['rec']>.1]
        ru=[dict(name=p['name'],share=p['ruy']/p['ypc']) for p in tg['players'] if p['ruy']>1.5] or [dict(name=t+' RB',share=20.)];n=sum(r['share'] for r in ru)+qc
        for r in ru: r['share']=R(r['share']/n)
        ru.append(dict(name='QB',share=R(qc/n),ypc=R((q.dy+pq.dy+45)/(q.dc+pq.dc+15))));return dict(name=t,kicker_shift=0.0,offense=off,defense=dfn,receivers=rx,rushers=ru)
P_PLAY={'Did Not Participate In Practice':.50,'Limited Participation in Practice':.76,'Full Participation in Practice':.86}   # how often Questionable starters played, 2021-2026 (1,569 cases)
def write(here,season,week,games,now,FI,status,practice={}):
    I=Inputs(season,week);os.makedirs(f'{here}/matchups',exist_ok=True);made=[]
    for e in games:
        if e['done']: continue
        g=FI.loc[e['game_id']];T={};av=[]
        for s in('home','away'):
            t=e[s];z=now[(now.game_id==e['game_id'])&(now.posteam==t)];q=z[z.pos=='QB']
            if not len(q): break
            q=q.iloc[0];f=lambda v,d=0.:d if v!=v else round(float(v),3)
            pl=[dict(name=p.player,rec=f(p.p_rec),recy=f(p.p_recy),ruy=f(p.p_ruy),atd=f(p.p_atd),ctch=f(min(.92,max(.45,p.ctch))),ypc=f(p.ypc,4.2)) for p in z[z.pos!='QB'].sort_values('p_recy',ascending=False).itertuples()]
            T[s]=dict(pts=round((e['final_total']+(1 if s=='home' else -1)*e['final_margin'])/2,2),pay=f(q.p_pay),qb_ruy=f(q.p_ruy),qb_atd=f(q.p_atd),players=pl);T[s+'_qb']=(q.pid,q.player)
            for p in z[z.pos!='QB'].itertuples():
                if status.get(p.pid)=='Questionable' and f(p.p_recy)+f(p.p_ruy)>=20: av.append((f(p.p_recy)+f(p.p_ruy),s,p.player,f(p.p_recy)>.8 and f(p.p_rec)>.1,f(p.p_ruy)>1.5,P_PLAY.get(practice.get(p.pid),.74)))
        if 'home_qb' not in T or 'away_qb' not in T: continue
        m=dict(_about=f"Week {week}, {e['date']} {e['time']} ET. {e['away']} at {e['home']}. Made by run_week.py.",_edit="Add legs with Polymarket prices (\"market\": 0.57) or American odds (\"odds\": -110). After inactives, set p_play to 1 or 0.",league={k:round(float(v),4) for k,v in I.lg.items()},game=dict(home_field=0.0 if g.location=='Neutral' else .03,ml_ties='half',market_weight=.7,playoff=g.game_type!='REG'))
        for s in('home','away'): m[s]=I.team(e[s],*T[s+'_qb'],T[s])
        m['targets']={s:T[s] for s in('home','away')};m['availability']=[]
        for _,s,n,a,b,pp in sorted(av,reverse=True)[:3]:
            o={};o.update({'drop_receivers':[n]} if a else {});o.update({'drop_rushers':[n]} if b else {});m['availability'].append(dict(player=n,p_play=pp,if_out={s:o}))
        L=[];O=lambda v:None if v!=v else int(v)
        if e['line'] is not None:
            for s,sg in(('home',-1),('away',1)):
                L.append(dict(type='moneyline',team=s,label=f"{e[s]} ML",odds=O(g[s+'_moneyline'])));x=sg*e['line'];L.append(dict(type='spread',team=s,line=x,label=f"{e[s]} {x:+g}",odds=O(g.get(s+'_spread_odds',np.nan))))
            for s in('over','under'): L.append(dict(type='total',side=s,line=e['total'],label=f"{s} {e['total']:g}",odds=O(g.get(s+'_odds',np.nan))))
        m['legs']=[{k:v for k,v in l.items() if v is not None} for l in L];m['combos']=[];p=f"{here}/matchups/{e['away']}_at_{e['home']}.json";json.dump(m,open(p,'w'),indent=1);made.append(os.path.basename(p))
    return made
