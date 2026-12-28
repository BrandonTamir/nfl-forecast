"""Turn a projected average (e.g. 62 receiving yards) into the chance of clearing any number."""
import numpy as np,pandas as pd
K=1500
class Dist:
    def __init__(s,oos):
        s.T={}
        for t in('recy','rec','ruy','pay','patd'):
            d=oos[oos['p_'+t].notna()&oos[t].notna()&(oos['p_'+t]>.05)]
            for grp,q in((('QB',d[d.pos=='QB']),('SK',d[d.pos!='QB'])) if t=='ruy' else (('ALL',d),)):
                q=q.sort_values('p_'+t);s.T[t,grp]=(q['p_'+t].values,q[t].values.astype(float))
    def prob(s,t,mu,line,pos='SK'):
        p,a=s.T[t,('QB' if pos=='QB' else 'SK') if t=='ruy' else 'ALL'];k=min(K,len(p)//3)
        i=np.searchsorted(p,mu);lo=max(0,min(i-k//2,len(p)-k));r=a[lo:lo+k]*(mu/p[lo:lo+k])
        if t in('rec','patd'): r=a[lo:lo+k]+0.*r
        return float((r>=line).mean())
if __name__=='__main__':
    from ratings import D
    o=pd.read_parquet(f'{D}/pl_oos.parquet')
    for t,L,k in(('recy',(25,40,50,70,100),None),('rec',(3,5,7),None),('ruy',(40,50,70,100),None),('pay',(200,225,250,275,300),None),('patd',(1,2,3),None)):
        for l in L:
            R=[]
            for s in(2023,2024,2025,2026):
                ds=Dist(o[o.season<s]);q=o[(o.season==s)&o['p_'+t].notna()&o[t].notna()&(o['p_'+t]>.05)]
                if t=='ruy': q=q[q.pos!='QB']
                if t in('recy','rec'): q=q[q.p_recy>10]
                R.append(pd.DataFrame({'p':[ds.prob(t,m,l) for m in q['p_'+t]],'y':(q[t].values>=l)*1.}))
            R=pd.concat(R);b=pd.cut(R.p,[-.01,.1,.2,.3,.4,.5,.6,.7,.8,1.01]);g=R.groupby(b,observed=True).agg(p=('p','mean'),y=('y','mean'),n=('y','size'));print(t,l,'brier',((R.p-R.y)**2).mean().round(4),' | '.join(f'{a:.2f}->{c:.2f}({n})' for a,c,n in g.itertuples(index=False)))
