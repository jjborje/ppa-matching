@echo off
echo ============================================
echo   EU Electricity Emission Factors
echo   Starting Streamlit web app...
echo ============================================
echo.
echo The app will open in your browser at http://localhost:8501
echo Press Ctrl+C in this window to stop the app.
echo.
streamlit run "%~dp0emission_factors_web.py"
pause
