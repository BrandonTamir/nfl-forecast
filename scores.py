"""Step 3: turn an expected margin and total into a full grid of final scores (key numbers included)."""
import numpy as np,pandas as pd,json,os
from ratings import D,load
M=76
h=np.arange(M)[:,None];a=np.arange(M)[None,:];MAR=h-a;TOT=h+a
def fit(games,iters=40):
    g=games[games.home_score.notna()&games.spread_line.notna()&games.total_line.notna()]
    sm=(g.result-g.spread_line).std();st=(g.total-g.total_line).std()
    hs=g.home_score.astype(int).values.clip(0,M-1);as_=g.away_score.astype(int).values.clip(0,M-1)
    fs=np.bincount(np.r_[hs,as_],minlength=M).astype(float)+.3;fs/=fs.sum()
    fm=np.bincount(np.abs(hs-as_),minlength=M).astype(float)+.3;fm/=fm.sum()
    Ks=np.ones(M);Km=np.ones(M)
    # typical games: average grid over a sample of lines
    smp=g.sample(min(400,len(g)),random_state=1);S=[(x,y) for x,y in zip(smp.spread_line,smp.total_line)]
    base=[np.exp(-(MAR-x)**2/(2*sm**2)-(TOT-y)**2/(2*st**2)) for x,y in S];ab=np.abs(MAR)
    for _ in range(iters):
        G=np.zeros((M,M));W=Ks[:,None]*Ks[None,:]*Km[ab]
        for b in base: z=b*W;G+=z/z.sum()
        G/=len(base);ps=(G.sum(1)+G.sum(0))/2;Ks*=(fs/ps)**.6;Ks/=np.exp(np.log(Ks[10:35]).mean())
        W=Ks[:,None]*Ks[None,:]*Km[ab];G=np.zeros((M,M))
        for b in base: z=b*W;G+=z/z.sum()
        G/=len(base);pm=np.bincount(ab.ravel(),G.ravel(),minlength=M);Km*=(fm/pm)**.6
    return dict(sm=float(sm),st=float(st),Ks=Ks.tolist(),Km=Km.tolist())
def grid(mu,tot,P):
    Ks=np.array(P['Ks']);Km=np.array(P['Km']);W=Ks[:,None]*Ks[None,:]*Km[np.abs(MAR)];x,y=mu,tot
    for _ in range(12):                       # nudge the centre so the grid's own averages equal mu and tot
        G=np.exp(-(MAR-x)**2/(2*P['sm']**2)-(TOT-y)**2/(2*P['st']**2))*W;G/=G.sum()
        x+=mu-(G*MAR).sum();y+=tot-(G*TOT).sum()
    return G
def summary(G,line=None,total=None):
    r=dict(home=G[MAR>0].sum(),away=G[MAR<0].sum(),tie=G[MAR==0].sum())
    if line is not None: r['cover']=G[MAR>line].sum();r['push']=G[MAR==line].sum()
    if total is not None: r['over']=G[TOT>total].sum();r['tpush']=G[TOT==total].sum()
    return {k:float(v) for k,v in r.items()}
if __name__=='__main__':
    g,_,_=load();P=fit(g[g.season<2020]);t=g[(g.season>=2020)&g.result.notna()&g.spread_line.notna()]
    R=[summary(grid(x,y,P),x,y) for x,y in zip(t.spread_line,t.total_line)];R=pd.DataFrame(R)
    y=np.where(t.result>0,1,np.where(t.result<0,0,.5));p=R.home+R.tie/2;print('brier from line via grid',((p.values-y)**2).mean(),'SDs',P['sm'],P['st'],'tie pred',R.tie.mean(),'actual',(t.result==0).mean())
    # moneyline version
    def ip(m): return np.where(m<0,-m/(-m+100),100/(m+100))
    k=t.home_moneyline.notna();ph=ip(t.home_moneyline[k]);pa=ip(t.away_moneyline[k]);print('brier moneyline devig',((ph/(ph+pa)-y[k.values])**2).mean(),'same games grid',((p.values[k.values]-y[k.values])**2).mean())
    for lo,hi in((.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1)):
        f=np.maximum(p,1-p).values;w=np.where(p.values>.5,y,1-y);m=(f>=lo)&(f<hi);print(lo,m.sum(),f[m].mean().round(3),w[m].mean().round(3))
    for m in(1,2,3,4,6,7,10,14):print(m,'model',np.mean([grid(x,y2,P)[np.abs(MAR)==m].sum() for x,y2 in list(zip(t.spread_line,t.total_line))[:150]]).round(3),'actual',(t.result.abs()==m).mean().round(3))
    P=fit(g);json.dump(P,open(f'{D}/scorefit.json','w'))
