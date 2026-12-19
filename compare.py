import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits
from prepare import ROOT, cache, official_split
from src.optimized import classifier, project, kernel

OUT = ROOT / 'outputs'


def metrics(y, score, t):
    cm = confusion_matrix(y, score >= t)
    a,b,c,d = map(int, cm.ravel())
    return dict(accuracy=(a+d)/len(y), balanced=(a/(a+b)+d/(c+d))/2,
                cat_recall=a/(a+b), cat_precision=a/max(1,a+c),
                precision=d/max(1,b+d), recall=d/(c+d),
                auc=float(roc_auc_score(y, score)), confusion=cm.tolist())


def compare(x,y,w,m,extra=False):
    gs = [1,1.4,1.8] if extra else [.3,.7,1] if m else [1]
    cs = [8,20] if extra else [1,4,12] if m else [1,4]
    scores = {(g,c):np.zeros(len(y)) for g in gs for c in cs}
    for fit,val in StratifiedKFold(3,shuffle=True,random_state=42).split(x,y):
        a,s = project(x[fit,:1+int(m)], w)
        b,_ = project(x[val,:1+int(m)], w,s)
        for g in gs:
            gram = kernel(a,a,g).astype(float)
            check = kernel(b,a,g).astype(float)
            for c in cs:
                svc = classifier(c).fit(gram,y[fit])
                scores[g,c][val] = svc.decision_function(check)
                del svc
            del gram,check
    return [dict(weights=w,mirror=m,gamma=g,C=c,threshold=t,**metrics(y,v,t))
            for (g,c),v in scores.items() for t in ([0,.05,.1] if extra else [0,-.1,.1])]


def run():
    train,_ = official_split()
    x,y = cache(train),train.label.to_numpy()
    rows = []
    for w,m in [([1],False),([1,1],False),([1,1],True),([1,1,1],True),
                ([1,1,1,1],True),([1,1,3,1],True)]:
        trials = compare(x,y,w,m)
        rows.extend(trials)
        print(max(trials,key=lambda r:r['accuracy']),flush=True)
        (OUT/'cv.json').write_text(json.dumps(rows,indent=2))
    refine(rows,x,y)


def refine(rows,x,y):
    for w in [[1,1,1],[1,1,1,1]]:
        rows.extend(compare(x,y,w,True,extra=True))
        print('Affinage',w,flush=True)
    (OUT/'cv.json').write_text(json.dumps(rows,indent=2))
    baseline = rows[0]
    valid = [r for r in rows if r['balanced']>=baseline['balanced']-.01
             and r['cat_recall']>=baseline['cat_recall']-.02]
    best = max(valid,key=lambda r:(r['accuracy'],r['balanced'],r['auc'],-abs(r['threshold'])))
    print('CHOIX',best)
    (OUT/'selection.json').write_text(json.dumps(best,indent=2))


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
