"""Step 1: boil play-by-play down to one row per team per game."""
import pandas as pd, numpy as np, os, sys
D=os.environ.get('NFL_DATA',os.path.join(os.path.dirname(os.path.abspath(__file__)),'data'))
C=['game_id','season','week','season_type','posteam','defteam','home_team','away_team','epa','success','pass','rush','qb_dropback','wp','play_type',
   'interception','fumble_lost','special','yards_gained','passer_player_id','passer_player_name','rusher_player_id','rusher_player_name','receiver_player_id','receiver_player_name','qb_kneel','qb_spike','sack','cpoe',
   'pass_attempt','complete_pass','passing_yards','rushing_yards','receiving_yards','pass_touchdown','rush_touchdown','air_yards','yardline_100','two_point_attempt','id','name','qb_scramble','drive','posteam_type','down','td_player_id','td_team','rush_attempt','lateral_reception','lateral_rush']
def load(y): return pd.read_parquet(f'{D}/pbp_{y}.parquet',columns=C)
def teamgames(p):
    q=p[((p['pass']==1)|(p['rush']==1))&p.epa.notna()&(p.qb_kneel!=1)&(p.qb_spike!=1)&(p.two_point_attempt!=1)].copy()
    q['w']=np.where((q.wp>.04)&(q.wp<.96),1.0,.35)           # garbage time counts about a third
    q['to']=((q.interception==1)|(q.fumble_lost==1)).astype(float)
    q['epa_c']=q.epa.clip(-4.5,4.5)                          # turnovers/huge plays capped: they repeat poorly
    k=['game_id','season','week','posteam','defteam']
    def wm(d,c): 
        g=d.assign(x=d[c]*d.w).groupby(k); return g.x.sum()/g.w.sum()
    o=pd.DataFrame({'epa':wm(q,'epa_c'),'sr':wm(q,'success')})
    o['pepa']=wm(q[q['pass']==1],'epa_c'); o['repa']=wm(q[q['rush']==1],'epa_c')
    o['ed']=wm(q[q.down<=2],'epa_c')
    g=q.groupby(k); o['plays']=g.size(); o['wsum']=g.w.sum(); o['to']=g.to.sum(); o['prate']=g['pass'].mean()
    s=p[(p.special==1)&p.epa.notna()]; o['st']=s.assign(e=s.epa.clip(-4,4)).groupby(k).e.sum(); o['st']=o.st.fillna(0)
    return o.reset_index()
def qbgames(p):
    q=p[(p.qb_dropback==1)&p.epa.notna()&p.id.notna()&(p.qb_spike!=1)&(p.two_point_attempt!=1)].copy(); q['e']=q.epa.clip(-4.5,4.5)
    a=q.groupby(['game_id','season','week','posteam','defteam','id']).agg(name=('name','first'),db=('e','size'),epa=('e','sum'),sr=('success','sum'),cpoe=('cpoe','sum'),n_cp=('cpoe','count')).reset_index()
    return a
if __name__=='__main__':
    T,Q=[],[]
    for y in range(2015,2027):
        p=load(y); T.append(teamgames(p)); Q.append(qbgames(p))
    pd.concat(T).to_parquet(f'{D}/tg.parquet'); pd.concat(Q).to_parquet(f'{D}/qbg.parquet')
    t=pd.concat(T); print(t.groupby('season').size().to_dict()); print(t.tail(3).T)
