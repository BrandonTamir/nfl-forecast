"""Simulated games packed for the combo builder on the board: one bit per simulated game per leg."""
import base64,copy,json,numpy as np
import CLAUDENFLdraft5 as d5
def pack(path,sims):
    cfg=json.load(open(path,encoding='utf-8'));cfg['availability']=[]                 # a questionable player is assumed to play: if he sits, his leg is void anyway
    G,ctx=d5.run(cfg,sims,7);a=G.get;h,w=a('home|pts'),a('away|pts');H,A=cfg['home']['name'],cfg['away']['name'];L=[];out=[]
    add=lambda grp,lab,hit:out.append([grp,lab,base64.b64encode(np.packbits(hit)).decode()]) if .01<hit.mean()<.99 else None
    m=h-w;t=h+w;add('Game',f'{H} to win',m>0);add('Game',f'{A} to win',m<0)
    sp=[l for l in cfg['legs'] if l['type']=='spread' and l['team']=='home'];tl=[l for l in cfg['legs'] if l['type']=='total']
    base=-sp[0]['line'] if sp else round(float(m.mean()));c=np.floor(base)+.5
    for x in sorted({base,c-4,c-3,c-2,c-1,c,c+1,c+2,c+3,c+4}): add('Game',f'{H} {-x:+g}',m>x);add('Game',f'{A} {x:+g}',m<x)
    b=tl[0]['line'] if tl else round(float(t.mean()));c=np.floor(b)+.5
    for x in sorted({b,c-6,c-3,c-1,c,c+1,c+3,c+6}): add('Game',f'Over {x:g}',t>x);add('Game',f'Under {x:g}',t<x)
    for s,n,z in(('home',H,h),('away',A,w)):
        c=np.floor(z.mean())+.5
        for x in(c-4,c,c+4): add('Game',f'{n} over {x:g} points',z>x);add('Game',f'{n} under {x:g} points',z<x)
    for s in('away','home'):
        M=ctx['Ms'][0][s];q=M['qb'];y=a(q+'|pass_yds')
        for l in(175,200,225,250,275,300,325): add(q,f'{q} {l}+ pass yards',y>=l);add(q,f'{q} under {l} pass yards',y<l)
        for l in(1,2,3): add(q,f'{q} {l}+ pass TD',a(q+'|pass_td')>=l)
        add(q,f'{q} 1+ interception',a(q+'|int')>=1);add(q,f'{q} TD (rushing)',a(q+'|any_td')>0)
        for l in(10,20,30,40,50): add(q,f'{q} {l}+ rush yards',a(q+'|rush_yds')>=l)
        ps=sorted(cfg['targets'][s]['players'],key=lambda p:-(p['recy']+p['ruy']))
        for p in ps[:8]:
            n=p['name']
            if p['recy']+p['ruy']<10: continue
            add(n,f'{n} TD',a(n+'|any_td')>0);add(n,f'{n} 2+ TD',a(n+'|any_td')>1)
            if p['ruy']>=10:
                for l in(25,40,50,60,70,80,100): add(n,f'{n} {l}+ rush yards',a(n+'|rush_yds')>=l)
            if p['recy']>=10:
                for l in(25,40,50,60,70,80,100): add(n,f'{n} {l}+ rec yards',a(n+'|rec_yds')>=l)
                for l in(2,3,4,5,6,7): add(n,f'{n} {l}+ catches',a(n+'|rec')>=l)
    return dict(n=sims,legs=out)
