@echo off
cd /d "c:\NHSMC Project"
start cmd /k "C:\Users\xpoht\AppData\Local\Programs\Python\Python313\python.exe" app/app.py
timeout /t 3 /nobreak >nul
start "" "http://localhost:5000"
