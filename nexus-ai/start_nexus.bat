@echo off
title NEXUS AI Launcher
color 0B

:: Ensure we are in the script's directory (nexus-ai)
cd /d "%~dp0"

echo ===================================================
echo               NEXUS AI - AUTONOMOUS OS             
echo ===================================================
echo.
echo Starting the AI Backend (Port 8000)...
start "NEXUS AI Backend" cmd /k "title NEXUS AI Backend & cd /d "%~dp0" & python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload"

echo Starting the Next.js Frontend (Port 3000)...
start "NEXUS AI Frontend" cmd /k "title NEXUS AI Frontend & cd /d "%~dp0frontend-web" & npm run dev"

echo.
echo ===================================================
echo  Both servers are booting up in separate windows!
echo  Please wait 5 seconds, then open:
echo  http://localhost:3000
echo ===================================================
echo.
pause
