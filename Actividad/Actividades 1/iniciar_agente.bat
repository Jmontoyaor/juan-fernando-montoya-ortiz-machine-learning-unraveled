@echo off
rem Starts what the "Agentes y RAG" page needs, locally (Windows):
rem   1. Ollama (only if it is not already running) allowing the page's origins,
rem   2. the qwen2.5:1.5b chat model (downloaded once, about 1 GB),
rem   3. the repository's docs folder on http://localhost:8000,
rem   4. the browser at http://localhost:8000/mnist/agentes.html.
rem Close this window or press Ctrl+C to stop what was started here.
setlocal
set "HERE=%~dp0"
set "DOCS=%HERE%..\..\docs"
if "%PORT%"=="" set "PORT=8000"
if "%MODEL%"=="" set "MODEL=qwen2.5:1.5b"
set "ORIGINS=https://jmontoyaor.github.io,http://localhost:*,http://127.0.0.1:*"
set "PAGE=http://localhost:%PORT%/mnist/agentes.html"
set "STARTED_OLLAMA=0"

where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama no esta instalado. Descargalo en https://ollama.com/download y vuelve a ejecutar este archivo.
  pause
  exit /b 1
)
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
  echo Falta Python 3 ^(se usa para servir la pagina^). Instalalo desde https://www.python.org/downloads/ y vuelve a ejecutar este archivo.
  pause
  exit /b 1
)
if not exist "%DOCS%\mnist\agentes.html" (
  echo No se encuentra "%DOCS%\mnist\agentes.html". Ejecuta este archivo desde una copia completa del repositorio.
  pause
  exit /b 1
)

rem 1. Ollama: reuse a running one only if it already accepts the page's origin.
curl.exe -s -o nul --max-time 2 http://localhost:11434/api/tags
if errorlevel 1 goto start_ollama
for /f %%C in ('curl.exe -s -o nul -w "%%{http_code}" --max-time 3 -H "Origin: https://jmontoyaor.github.io" http://localhost:11434/api/tags') do set "CODE=%%C"
if "%CODE%"=="200" (
  echo Ollama ya esta corriendo y acepta la pagina: se reutiliza ^(no se detendra al salir^).
  goto model
)
echo Ollama ya esta corriendo, pero rechaza el origen de la pagina ^(HTTP %CODE%^).
echo No lo detengo porque no lo inicie yo. Cierralo ^(icono de la bandeja ^> Quit, o "taskkill /IM ollama.exe /F"^) y vuelve a ejecutar este archivo.
echo Si prefieres iniciarlo a mano, en PowerShell:
echo   $env:OLLAMA_ORIGINS="%ORIGINS%"; ollama serve
pause
exit /b 1

:start_ollama
echo Iniciando Ollama con OLLAMA_ORIGINS permitiendo la pagina...
set "OLLAMA_ORIGINS=%ORIGINS%"
start "Ollama agente" /min cmd /c "ollama serve"
set "STARTED_OLLAMA=1"
set /a TRIES=0
:wait_ollama
curl.exe -s -o nul --max-time 1 http://localhost:11434/api/tags
if not errorlevel 1 goto model
set /a TRIES+=1
if %TRIES% GEQ 30 (
  echo Ollama no respondio a tiempo. Revisa que el puerto 11434 este libre.
  goto cleanup_fail
)
timeout /t 1 /nobreak >nul
goto wait_ollama

:model
ollama list | findstr /b /c:"%MODEL% " >nul
if errorlevel 1 (
  echo Descargando %MODEL% ^(una sola vez, cerca de 1 GB^)...
  ollama pull %MODEL%
  if errorlevel 1 (
    echo No se pudo descargar %MODEL%.
    goto cleanup_fail
  )
) else (
  echo Modelo %MODEL% ya instalado.
)

rem 3-4. Static server for docs and browser.
curl.exe -s -o nul --max-time 1 http://localhost:%PORT%/
if not errorlevel 1 (
  echo El puerto %PORT% ya esta en uso. Liberalo o usa otro: set PORT=8001 y vuelve a ejecutar.
  goto cleanup_fail
)
echo Pagina: %PAGE%   ^(Ctrl+C o cerrar la ventana para salir^)
start "" "%PAGE%"
%PY% -m http.server %PORT% --bind 127.0.0.1 --directory "%DOCS%"

if "%STARTED_OLLAMA%"=="1" taskkill /FI "WINDOWTITLE eq Ollama agente*" /T /F >nul 2>nul
endlocal
exit /b 0

:cleanup_fail
if "%STARTED_OLLAMA%"=="1" taskkill /FI "WINDOWTITLE eq Ollama agente*" /T /F >nul 2>nul
pause
exit /b 1
