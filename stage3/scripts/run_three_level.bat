@echo off
rem Three-level decoding (hierarchical VAE with conditional prior p(z | H)): 4 arms x 5000 steps
rem (about 17 min each on an RTX 4060), then full generation scored by the causal judge.
rem   reverse8g8 rank 8   main arm
rem   reverse8g8 rank 0   question 3: do the 4 z need a joint prior (rank 0 = independent given H)?
rem   forward8 rank 8     question 1: given z and H, does reverse still help at the seams?
rem   causal rank 8       upper bound (token by token, no parallelism)
rem Finished runs (final.json) are skipped; an unfinished run directory is deleted and retrained,
rem so the sweep can be resumed after Ctrl+C.
cd /d D:\Code\latent-ar-async-decoder
set PY=D:\Code\venv313\Scripts\python.exe
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set OUT=runs\three-level
set LOG=runs\three-level\status.txt
if not exist %OUT% mkdir %OUT%
echo [%date% %time%] start three-level sweep >> %LOG%
call :run reverse8g8-r8-zgroup-w1-cap16-s42 --schedule reverse --stagger 8 --segment 8
call :run reverse8g8-r0-zgroup-w1-cap16-s42 --schedule reverse --stagger 8 --segment 8 --prior-rank 0
call :run forward8-r8-zgroup-w1-cap16-s42 --schedule forward --stagger 8
call :run causal-r8-zgroup-w1-cap16-s42 --schedule causal
echo [%date% %time%] training done, sampling >> %LOG%
%PY% -m stage3.three_level.samples --root %OUT% --runs reverse8g8-r8-zgroup-w1-cap16-s42 reverse8g8-r0-zgroup-w1-cap16-s42 forward8-r8-zgroup-w1-cap16-s42 causal-r8-zgroup-w1-cap16-s42 --z prior posterior --out %OUT%\samples-s11.json > %OUT%\samples-s11.log 2>&1
if errorlevel 1 (echo [%date% %time%] FAILED sampling >> %LOG%) else (echo [%date% %time%] three-level sweep done >> %LOG%)
goto :eof
:run
if exist %OUT%\%1\final.json (echo [%date% %time%] skip finished %1 >> %LOG% & goto :eof)
if exist %OUT%\%1 rmdir /s /q %OUT%\%1
echo [%date% %time%] begin %1 >> %LOG%
%PY% -m stage3.three_level.train --out %OUT% %2 %3 %4 %5 %6 %7 %8 %9 > %OUT%\%1.log 2>&1
if errorlevel 1 (echo [%date% %time%] FAILED %1 >> %LOG%) else (echo [%date% %time%] finished %1 >> %LOG%)
goto :eof
