import subprocess
import sys
import time
from urllib.request import urlopen
from pathlib import Path
from streamlit.testing.v1 import AppTest
import joblib

base = Path(__file__).resolve().parent
from src.paths import DATA_DIR
images = DATA_DIR/'images'
bundle = joblib.load(base/'models/petvision.joblib')
url = 'http://127.0.0.1:8509/_stcore/health'
server = subprocess.Popen([sys.executable,'-B','-m','streamlit','run','app.py','--server.headless=true'],cwd=base)
try:
    for _ in range(60):
        assert server.poll() is None, 'Serveur arrêté'
        try:
            with urlopen(url,timeout=2) as r:
                assert r.read().strip()==b'ok'
                print('Health OK')
                break
        except OSError:
            time.sleep(.5)
    else:
        raise TimeoutError(url)
    for name in ['Abyssinian_54.jpg','american_bulldog_207.jpg','invalide.jpg']:
        data = b'bad' if name=='invalide.jpg' else (images/name).read_bytes()
        app = AppTest.from_file(str(base/'app.py'),default_timeout=90).run()
        app.file_uploader[0].upload(name,data,'image/jpeg').run()
        assert not app.exception, app.exception
        if data==b'bad':
            assert app.error and not app.success
            print(name,app.error[0].value)
        else:
            label = bundle['labels'][bundle['model'].predict([data])[0]]
            assert app.success[0].value.endswith(label)
            print(name,label)
    assert server.poll() is None
finally:
    if server.poll() is None:
        server.terminate()
        server.wait(timeout=15)
