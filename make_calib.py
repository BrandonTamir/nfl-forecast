"""Rebuild calib.parquet (yardage odds) and pl_oos.parquet: every season predicted from earlier seasons only."""
import pandas as pd
from ratings import D
import players2 as p2
from players import box
F=pd.read_parquet(f'{D}/feat.parquet').set_index('game_id');G=F[F.season>=2018];x,v=box();L=int(G.season.max());u=p2.features(p2.table(x,G,{y:'ina' for y in range(2018,L+1)}),v,G)
for s in range(2021,L+1): u=p2.fit_predict(u,s,('recy','rec','ruy','pay','patd','atd'))
o=u[(u.season>=2021)&u.use&u.played].copy();o.to_parquet(f'{D}/pl_oos.parquet');c=o[['season','pos','recy','rec','ruy','pay','patd','p_recy','p_rec','p_ruy','p_pay','p_patd']];c=c[c[[z for z in c if z[:2]=='p_']].notna().any(axis=1)];c.astype({z:'float32' for z in c if z not in('season','pos')}).to_parquet('calib.parquet');print(len(c))
