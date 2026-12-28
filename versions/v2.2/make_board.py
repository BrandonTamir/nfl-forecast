import json,os,sys,datetime
H=os.path.dirname(os.path.abspath(__file__))
def make(season,week,note=''):
    g=json.load(open(f'{H}/out/{season}_week{week}.json'));d=dict(week=week,games=g,track=json.load(open(f'{H}/track.json')),note=note);c=f'{H}/out/{season}_week{week}_combos.json';d['combos']=json.load(open(c)) if os.path.exists(c) else {}
    s=open(f'{H}/board_template.html',encoding='utf-8').read().replace('/*DATA*/null',json.dumps(d,ensure_ascii=False).replace('</','<\\/'));p=f'{H}/out/board.html';open(p,'w',encoding='utf-8').write(s);return p
if __name__=='__main__': print(make(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else ''))
