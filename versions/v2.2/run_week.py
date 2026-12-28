"""One command: python run_week.py            -> next unplayed week, this season
   options:     --season 2026 --week 17 --skip-download
Edit overrides.json first for late news (starting QBs, players out, lines you want to use)."""
import argparse,json,os,sys,urllib.request,datetime as dt
HERE=os.path.dirname(os.path.abspath(__file__));os.environ.setdefault('NFL_DATA',os.path.join(HERE,'data'))
import numpy as np,pandas as pd
D=os.environ['NFL_DATA'];os.makedirs(D,exist_ok=True)
REL='https://github.com/nflverse/nflverse-data/releases/download/'
def get(url,path,force):
    if os.path.exists(path) and not force: return
    print('  downloading',os.path.basename(path));urllib.request.urlretrieve(url,path+'.tmp');os.replace(path+'.tmp',path)
def download(season):
    for y in range(2015,season+1): get(f'{REL}pbp/play_by_play_{y}.parquet',f'{D}/pbp_{y}.parquet',y==season)
    for y in range(2018,season+1):
        for a in('snap_counts/snap_counts','injuries/injuries','weekly_rosters/roster_weekly'): get(f'{REL}{a}_{y}.parquet',f"{D}/{a.split('/')[1]}_{y}.parquet",y==season)
    get(REL+'players/players.parquet',f'{D}/players.parquet',True)
    get('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv',f'{D}/games.csv',True)
    get('https://raw.githubusercontent.com/greerreNFL/nfeloqb/main/qb_elos.csv',f'{D}/qb_elos.csv',True)
ap=argparse.ArgumentParser();ap.add_argument('--season',type=int,default=2026);ap.add_argument('--week',type=int);ap.add_argument('--skip-download',action='store_true');A=ap.parse_args()
if not A.skip_download: print('Getting data');download(A.season)
import build_games as bg,ratings,scores,extra,players2 as pm
from players import box
from yards import Dist
from backtest import MF,TF
from sklearn.linear_model import Ridge
from scipy.stats import norm
print('Condensing play-by-play')
last=A.season
T=pd.concat([bg.teamgames(p) for p in map(bg.load,range(2015,last+1))]);T.to_parquet(f'{D}/tg.parquet')
Q=pd.concat([bg.qbgames(p) for p in map(bg.load,range(2015,last+1))]);Q.to_parquet(f'{D}/qbg.parquet')
g=pd.read_csv(f'{D}/games.csv',low_memory=False);s=A.season
w=A.week or int(g[(g.season==s)&g.home_score.isna()].week.min());print(f'Season {s}, week {w}')
ov=json.load(open(f'{HERE}/overrides.json')) if os.path.exists(f'{HERE}/overrides.json') else {}
ov=ov.get(f'{s}-{w}',{})
pl=pd.read_parquet(f'{D}/players.parquet').drop_duplicates('gsis_id').set_index('gsis_id')
R0=pd.read_parquet(f'{D}/roster_weekly_{s}.parquet');rw=min(w,int(R0.week.max()));R=R0[R0.week==rw].copy()
def pid(team,name):
    q=R[(R.team==team)&(R.full_name.str.lower()==name.lower())]
    if len(q)==0: q=R0[R0.full_name.str.lower()==name.lower()].tail(1)
    if len(q)==0: raise SystemExit(f'overrides.json: cannot find {name} ({team})')
    return q.gsis_id.iloc[0]
qbo={(s,w,t):pid(t,n) for t,n in ov.get('qb',{}).items()}
print('Rating teams and quarterbacks');F=ratings.build(qb_override=qbo)
allg,_,_=ratings.load();names=R0.drop_duplicates('gsis_id',keep='last');late=set(names[names.full_name.str.lower().isin({n.lower() for n in ov.get('out',[])})].gsis_id)
gid=allg[(allg.season==s)&(allg.week==w)].set_index('home_team').game_id;wind={gid[t]:v for t,v in ov.get('wind',{}).items() if t in gid.index}
F=extra.add(F,extra.missing(allg,s,extra=(s,w,late)),extra.weather(s),wind)
for (a,b,t),i in qbo.items():
    k=(F.season==s)&(F.week==w);F.loc[k&(F.home_team==t),['home_qb_id','home_qb_name']]=[i,ov['qb'][t]];F.loc[k&(F.away_team==t),['away_qb_id','away_qb_name']]=[i,ov['qb'][t]]
k=(F.season==s)&(F.week==w)
for t,l in ov.get('lines',{}).items():      # home team: [home spread as favourite +, total, home ML, away ML]
    F.loc[k&(F.home_team==t),['spread_line','total_line','home_moneyline','away_moneyline']]=l
def ridge(cols,y,line,tr,te):
    tr=tr[tr[cols].notna().all(axis=1)];m,sd=tr[cols].mean(),tr[cols].std()+1e-9;c=Ridge(alpha=100).fit((tr[cols]-m)/sd,.5*tr[y]+.5*tr[line]);return pd.Series(c.predict((te[cols].fillna(m)-m)/sd),index=te.index)
hist=F[(F.season*100+F.week<s*100+w)&F.result.notna()&F.spread_line.notna()];up=F[k].copy()
up['m_margin']=ridge(MF,'result','spread_line',hist,up);up['m_total']=ridge(TF,'total','total_line',hist,up)
KM,KT=.10,.0        # weight on the model when it disagrees with the line: measured on 2018-2026 games (total = none)
hasl=up.spread_line.notna();up['f_margin']=np.where(hasl,up.spread_line+KM*(up.m_margin-up.spread_line),up.m_margin);up['f_total']=np.where(hasl,up.total_line+KT*(up.m_total-up.total_line),up.m_total)
P=scores.fit(hist);G={}
print('Projecting players')
FI=F.copy();FI.loc[k,'spread_line']=up.f_margin;FI.loc[k,'total_line']=up.f_total;FI=FI.set_index('game_id')
x,v=box();x=x[x.season*100+x.week<s*100+w];st=pd.read_parquet(f'{D}/injuries_{s}.parquet');st=st[st.week==w].set_index('gsis_id').report_status.to_dict()
low=lambda k:{n.lower() for n in ov.get(k,[])};inn=low('in');FI.loc[(FI.season==s)&(FI.week==w),'result']=np.nan
FI=FI[(FI.season>=2018)&(FI.season*100+FI.week<=s*100+w)];u=pm.table(x,FI,{y:'ina' for y in range(2018,s+1)},(s,w,low('out'),inn))
c=(u.season==s)&(u.week==w);u.loc[c,'played']=False;u=pm.features(u,v,FI)
u=pm.fit_predict(u,s,('recy','rec','ruy','pay','patd','atd'),upto=s*100+w,seeds=(1,2,3))
todo=set(up[up.result.isna()].game_id);u=u[u.game_id.isin(todo)&u.use]
ds=Dist(pd.read_parquet(f'{HERE}/calib.parquet'));now=u
def players(gid,t):
    z=now[(now.game_id==gid)&(now.posteam==t)];q=z[z.pos=='QB'];o={}
    tag=lambda r:('Q' if st.get(r.pid)=='Questionable' and r.player.lower() not in inn else '')
    if len(q):
        r=q.iloc[0];o['qb']=dict(name=r.player,q=tag(r),yds=r.p_pay,td=r.p_patd,ry=r.p_ruy,atd=r.p_atd,**{f'p{l}':ds.prob('pay',r.p_pay,l) for l in(200,225,250,275)},td2=ds.prob('patd',r.p_patd,2),r25=ds.prob('ruy',r.p_ruy,25,'QB'))
    o['rec']=[dict(name=r.player,q=tag(r),yds=r.p_recy,rec=r.p_rec,atd=r.p_atd,**{f'p{l}':ds.prob('recy',r.p_recy,l) for l in(25,40,50,70)},r4=ds.prob('rec',r.p_rec,4),r5=ds.prob('rec',r.p_rec,5)) for r in z[z.pos!='QB'].sort_values('p_recy',ascending=False).head(5).itertuples()]
    o['rush']=[dict(name=r.player,q=tag(r),yds=r.p_ruy,atd=r.p_atd,**{f'p{l}':ds.prob('ruy',r.p_ruy,l) for l in(25,40,50,70)}) for r in z[z.pos=='RB'].sort_values('p_ruy',ascending=False).head(2).itertuples()]
    return o
ip=lambda m:-m/(-m+100) if m<0 else 100/(m+100)
res=[]
try:
    from zoneinfo import ZoneInfo;now_et=dt.datetime.now(ZoneInfo('America/New_York')).replace(tzinfo=None)
except Exception: now_et=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)-dt.timedelta(hours=5)
kicked=lambda r:dt.datetime.fromisoformat(f'{r.gameday}T{r.gametime}')<=now_et
for r in up.sort_values(['gameday','gametime']).itertuples():
    grd=scores.grid(r.f_margin,r.f_total,P);a=scores.summary(grd,r.spread_line,r.total_line) if r.spread_line==r.spread_line else scores.summary(grd)
    ow=scores.summary(scores.grid(r.m_margin,r.m_total,P));e=dict(game_id=r.game_id,date=r.gameday,time=r.gametime,away=r.away_team,home=r.home_team,line=r.spread_line,total=r.total_line,model_margin=r.m_margin,model_total=r.m_total,final_margin=r.f_margin,final_total=r.f_total,home_win=a['home']+a['tie']/2,away_win=a['away']+a['tie']/2,model_home_win=ow['home']+ow['tie']/2,home_cover=a.get('cover'),push=a.get('push'),over=a.get('over'),home_qb=r.home_qb_name,away_qb=r.away_qb_name,done=bool(r.result==r.result) or kicked(r),home_score=None if r.home_score!=r.home_score else int(r.home_score),away_score=None if r.away_score!=r.away_score else int(r.away_score))
    if r.home_moneyline==r.home_moneyline:
        h,b=ip(r.home_moneyline),ip(r.away_moneyline);q=h/(h+b);lo=lambda p:np.log(p/(1-p));bk=scores.summary(scores.grid(r.spread_line,r.total_line,P));bk=bk['home']+bk['tie']/2;z=1/(1+np.exp(-((1-KM)*(lo(q)+lo(bk))/2+KM*lo(e['model_home_win']))));e.update(ml_home=q,home_win=z,away_win=1-z)   # spread and moneyline averaged, then nudged by the model
    if not e['done']: e['players']={'home':players(r.game_id,r.home_team),'away':players(r.game_id,r.away_team)}
    res.append(e)
cl=lambda z:{a:cl(b) for a,b in z.items()} if isinstance(z,dict) else [cl(b) for b in z] if isinstance(z,list) else (None if isinstance(z,float) and z!=z else round(float(z),4) if isinstance(z,(float,np.floating)) else z)
os.makedirs(f'{HERE}/out',exist_ok=True);json.dump(cl(res),open(f'{HERE}/out/{s}_week{w}.json','w'),indent=1)
c=pd.DataFrame([{k:v for k,v in cl(e).items() if k!='players'} for e in res]);c.to_csv(f'{HERE}/out/{s}_week{w}_games.csv',index=False)
now[['game_id','posteam','player','pos','p_pay','p_patd','p_recy','p_rec','p_ruy','p_atd']].round(3).to_csv(f'{HERE}/out/{s}_week{w}_players.csv',index=False)
print(c[['away','home','line','model_margin','final_margin','home_win','model_home_win','total','model_total','away_qb','home_qb','home_score','away_score']].to_string());import make_board,matchups
prac=pd.read_parquet(f'{D}/injuries_{s}.parquet');prac=prac[prac.week==w].drop_duplicates('gsis_id',keep='last').set_index('gsis_id').practice_status.to_dict()
combos={}
try:
    made=matchups.write(HERE,s,w,res,now,FI,{k:v for k,v in st.items()},prac);print('Saved to matchups/ :',', '.join(made) or 'nothing left this week')
    import combo_data
    for f in made: combos[f[:-5]]=combo_data.pack(f'{HERE}/matchups/{f}',10000 if len(made)<=3 else 4000)
except Exception as ex: print('Could not finish the matchup or combo files:',repr(ex))
json.dump(combos,open(f'{HERE}/out/{s}_week{w}_combos.json','w'))
print('Saved to out/ :',os.path.basename(make_board.make(s,w,ov.get('note') or f"Built {dt.datetime.now():%A, %b %d at %I:%M %p}. Lines are the latest in the public nflverse file.")),'is the page to open')
