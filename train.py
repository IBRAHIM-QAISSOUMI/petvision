"""Réentraînement du choix figé et mesure sur le test Oxford."""
import csv
import joblib
import cv2
from compare import OUT, ROOT, json, metrics, np, cache, official_split, threadpool_limits
from src.optimized import PhotoSVM
from src.features import PetFeatures


def run():
    train,test = official_split()
    x = cache(train)
    raw = [p.read_bytes() for p in train.image_path.iloc[:10]]
    np.testing.assert_allclose(PetFeatures('HOG+HSV').fit_transform(raw), x[:10,0,:372])
    choice = json.loads((OUT/'selection.json').read_text())
    cfg = {k:choice[k] for k in ['weights','mirror','gamma','C','threshold']}
    print('Configuration', cfg)
    model = PhotoSVM(x,train.label.to_numpy(),cfg)
    path = ROOT/'models/petvision.joblib'
    joblib.dump(dict(model=model,labels=['Chat','Chien']),path)
    expected = model.predict(raw)
    del model
    model = joblib.load(path)['model']
    np.testing.assert_array_equal(expected,model.predict(raw))
    print('Recharge OK')
    scores = []
    for start in range(0,len(test),48):
        batch = test.image_path.iloc[start:start+48]
        scores.extend(model.decision_function([p.read_bytes() for p in batch]))
        if start % 960 == 0:
            print('Test',len(scores))
    scores = np.array(scores)
    y = test.label.to_numpy()
    pred = (scores>=cfg['threshold']).astype(int)
    with (OUT/'test.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['file','label','score','prediction'])
        writer.writerows(zip(test.image_path.map(lambda p:p.name),y,scores,pred))
    result = dict(train_size=len(train),validation=choice,test_size=len(y),
                  test=metrics(y,scores,cfg['threshold']))
    (OUT/'metrics.json').write_text(json.dumps(result,indent=2))
    print(result['test'])


if __name__ == '__main__':
    cv2.setNumThreads(1)
    with threadpool_limits(limits=2):
        run()
