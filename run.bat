@echo off
REM Navigate to the project directory
cd /d "C:\Local volume\Projects\Brain Tumour Detection"

REM Activate the virtual environment
call myenv\Scripts\activate

REM Run the Flask app
start "" cmd /k "py app.py"

REM Wait for the Flask server to start
timeout /t 10 > nul

REM Open the browser after waiting
start "" http://127.0.0.1:5000

REM Keep the terminal open
pause
