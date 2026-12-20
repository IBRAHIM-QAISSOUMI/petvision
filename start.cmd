@echo off
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\PetVision\.venv\Scripts\python.exe"
if not exist frontend\dist\index.html (
  call npm.cmd --prefix frontend run build
  if errorlevel 1 exit /b 1
)
"%PY%" -B -c "import http.client,json; c=http.client.HTTPConnection('127.0.0.1',8000,timeout=2); c.request('GET','/openapi.json'); d=json.load(c.getresponse()); exit(0 if d['info']['title']=='PetVision' and '/api/predict' in d['paths'] else 1)" 2>nul
if not errorlevel 1 (
  echo PetVision deja actif. Ouvrez http://127.0.0.1:8000
  exit /b 0
)
"%PY%" -B -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-use-colors
