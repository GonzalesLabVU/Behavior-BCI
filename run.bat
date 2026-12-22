@echo off
setlocal EnableExtensions DisableDelayedExpansion

rem ---------------------------
rem CONFIGURATION
rem ---------------------------

if defined BCI_WORK if /i "%~1"=="--worker" goto worker
if defined BCI_WORK if /i "%~1"=="--updated" goto handoff

title Behavior-BCI - run.bat

echo.
echo If this window closes unexpectedly:
echo     1. Fix any issues in the affected file
echo     2. Commit and push the corrected file to GitHub
echo     3. Double-click "bootstrap.bat" to restart the system
echo.

cd /d "%~dp0" || goto location
if not exist ".git\" goto location
if not defined TEMP goto tempfail

set "BCI_WORK=%TEMP%\Behavior-BCI-%RANDOM%-%RANDOM%-%RANDOM%"

mkdir "%BCI_WORK%" || goto tempfail
copy /b /y "%~f0" "%BCI_WORK%\worker.bat" >nul || goto tempfail

set "BCI_MODE=normal"
set "BCI_REV=unknown"
set "BCI_BRANCH="
set "BCI_TARGET="

rem ---------------------------
rem MAIN
rem ---------------------------

(
    rem Create a temporary execution copy and keep the original
    rem console open for error reporting
    "%ComSpec%" /d /v:off /c ""%BCI_WORK%\worker.bat" --worker"

    if errorlevel 1 (
        echo.
        echo ***STOP*** - Error detected during launch
        echo RIG=%COMPUTERNAME% FILE=run.bat
        echo.

        if not exist "%BCI_WORK%\explained" (
            if exist "%BCI_WORK%\python" (
                echo "launcher.py" is broken
                echo After fixing the error, double-click "run.bat"
            ) else if exist "%BCI_WORK%\setup" (
                echo "bootstrap.bat" is broken
                echo After fixing the error, double-click "run.bat"
            ) else if exist "%BCI_WORK%\dispatch" (
                echo "run.bat" broke during setup
                echo After fixing the error, double-click "bootstrap.bat"
            ) else (
                echo "run.bat" broke while updating
                echo After fixing the error, double-click "bootstrap.bat"
            )
        )

        set /p "BCI_ACK=Press Enter to continue . . ."
        del /q "%BCI_WORK%\*" >nul 2>&1
        rd "%BCI_WORK%" 2>nul
        exit /b 1
    )

    if not exist "%BCI_WORK%\complete" (
        echo ***STOP*** - No completion signal detected
        echo If "run.bat" needs repair, use "bootstrap.bat" after fixing it

        set /p "BCI_ACK=Press Enter to continue . . ."
        del /q "%BCI_WORK%\*" >nul 2>&1
        rd "%BCI_WORK%" 2>nul
        exit /b 1
    )

    del /q "%BCI_WORK%\*" >nul 2>&1
    rd "%BCI_WORK%" 2>nul
    exit /b 0
)

rem ---------------------------
rem SUBROUTINES
rem ---------------------------

rem :location
rem Handle execution from an invalid repository location
:location
echo.
echo ***STOP*** - "run.bat" cannot find the Behavior-BCI project
echo.

set /p "BCI_ACK=Press Enter to continue . . ."
exit /b 1

rem :tempfail
rem Handle temporary directory and file creation failures
:tempfail
echo.
echo ***STOP*** - "run.bat" could not make a temporary working copy
echo.

set /p "BCI_ACK=Press Enter to continue . . ."
exit /b 1

rem :worker
rem Acquire a session lock to guard against simultaneous launches
:worker
call :pipeline 9>".git\behavior-session.lock"

if not exist "%BCI_WORK%\started" goto busy
if not exist "%BCI_WORK%\complete" exit /b 1

exit /b 0

rem :busy
rem Instruct the operator to check for another active training session on this computer
:busy
echo.
echo ***STOP*** - Another session may be running or the project folder is read-only
echo.

type nul >"%BCI_WORK%\explained"
exit /b 1

rem :pipeline
rem Validate Git, check for local modifications, identify the active branch, and retrieve updates
:pipeline
type nul >"%BCI_WORK%\started"

set "GIT_TERMINAL_PROMPT=0"
set "GCM_INTERACTIVE=never"
set "LC_ALL=C"

set "REASON=Git is missing or cannot read this project"
git --version || goto updatefail
git rev-parse --short HEAD > "%BCI_WORK%\rev" || goto updatefail
set /p BCI_REV=<"%BCI_WORK%\rev"

echo Starting version %BCI_REV% on %COMPUTERNAME%

set "REASON=There are local changes; check the files listed above"
git diff --name-status --exit-code HEAD -- || goto updatefail
git diff --cached --name-status --exit-code || goto updatefail

set "REASON=Git could not determine the current branch"
git branch --show-current >"%BCI_WORK%\branch.raw" || goto updatefail

for /f "usebackq delims=" %%B in ("%BCI_WORK%\branch.raw") do >"%BCI_WORK%\branch" echo(%%B

set "REASON=The repository has no active branch or its branch name is invalid"
if not exist "%BCI_WORK%\branch" goto updatefail
findstr /r /x "[a-zA-Z0-9][a-zA-Z0-9._/-]*" "%BCI_WORK%\branch" >nul || goto updatefail
set /p BCI_BRANCH=<"%BCI_WORK%\branch"

set "REASON=Git could not determine the origin repository URL"
git remote get-url origin >"%BCI_WORK%\origin.raw" || goto updatefail

for /f "usebackq delims=" %%U in ("%BCI_WORK%\origin.raw") do >"%BCI_WORK%\origin" echo(%%U

set "REASON=The update source does not match the authorized Behavior-BCI repository"
if not exist "%BCI_WORK%\origin" goto updatefail
findstr /i /l /x /c:"https://github.com/GonzalesLabVU/Behavior-BCI.git" /c:"https://github.com/GonzalesLabVU/Behavior-BCI" /c:"git@github.com:GonzalesLabVU/Behavior-BCI.git" "%BCI_WORK%\origin" >nul || goto updatefail

if "%BCI_OFFLINE%"=="1" goto offline

echo Checking GitHub for updates to %BCI_BRANCH% . . .

set "REASON=Git could not download the update"
git -c http.lowSpeedLimit=1 -c http.lowSpeedTime=20 fetch --no-tags origin "refs/heads/%BCI_BRANCH%" >"%BCI_WORK%\fetch" 2>&1
if errorlevel 1 goto fetchfailed

set "REASON=This computer and GitHub have different histories"
git rev-parse --verify FETCH_HEAD >"%BCI_WORK%\target" || goto updatefail
set /p BCI_TARGET=<"%BCI_WORK%\target"
git merge-base --is-ancestor HEAD "%BCI_TARGET%" || goto updatefail

set "REASON=Git could not exclude CAD\ repository folder"
>"%BCI_WORK%\patterns" echo /*
>>"%BCI_WORK%\patterns" echo !/CAD/
git sparse-checkout set --no-cone --stdin <"%BCI_WORK%\patterns" || goto updatefail

set "REASON=The update could not be applied; check the files listed above"
git merge --ff-only --no-overwrite-ignore "%BCI_TARGET%" || goto updatefail
git rev-parse --short HEAD >"%BCI_WORK%\rev" || goto updatefail
set /p BCI_REV=<"%BCI_WORK%\rev"
set "BCI_OFFLINE=0"
goto dispatch

rem :fetchfailed
rem Distinguish recognized connectivity failures from other Git failures
:fetchfailed
type "%BCI_WORK%\fetch"
findstr /i /c:"Could not resolve host" /c:"Failed to connect" /c:"Connection timed out" /c:"Could not resolve hostname" /c:"Network is unreachable" /c:"Operation timed out" "%BCI_WORK%\fetch" >nul || goto updatefail

rem :offline
rem Allow the operator to continue using local file versions
:offline
set "REASON=Recovery needs internet; reconnect, then double-click "bootstrap.bat""
if "%BCI_MODE%"=="recovery" goto updatefail
if "%BCI_OFFLINE%"=="1" goto dispatch
set "BCI_OFFLINE=1"

echo OFFLINE - Updates and cloud features are unavailable

choice /c YN /n /m "Start with installed files and local saving only? [Y/N] "
if errorlevel 2 goto cancelled
if not errorlevel 1 goto cancelled
goto dispatch

rem :cancelled
rem Terminate startup if the operator declines offline operation
:cancelled
echo No training started

type nul >"%BCI_WORK%\explained"
exit /b 1

rem :dispatch
rem Compare the original and updated "run.bat" files
:dispatch
if "%BCI_OFFLINE%"=="1" echo OFFLINE - Using installed files and local saving only
echo Using %BCI_BRANCH% version %BCI_REV%

set "REASON="run.bat" is missing"
if not exist run.bat goto updatefail
type nul >"%BCI_WORK%\dispatch"
if "%BCI_MODE%"=="recovery" goto rerun

fc /b "%BCI_WORK%\worker.bat" "run.bat" >nul
if errorlevel 2 goto comparefail
if errorlevel 1 goto rerun
goto handoff

rem :rerun
rem Invoke the updated "run.bat" file without performing a second Git update
:rerun
echo Starting the current "run.bat" without a second update . . .
"%ComSpec%" /d /v:off /c "run.bat --updated"
exit /b %errorlevel%

rem :comparefail
rem handle execution-copy comparison failures
:comparefail
set "REASON=Windows could not compare the two versions of "run.bat""

rem :updatefail
rem Report repository update failures
:updatefail
echo.
echo UPDATE STOPPED - run.bat - %BCI_REV% - %COMPUTERNAME%
echo %REASON%
echo.
echo Do not delete any files; after checking the update, double-click "run.bat"

type nul >"%BCI_WORK%\explained"
exit /b 1

rem :handoff
rem Invoke "bootstrap.bat" in normal initialization mode
:handoff
type nul >"%BCI_WORK%\setup"
if not exist "bootstrap.bat" (
    echo ***STOP*** - "bootstrap.bat" is missing
    exit /b 1
)

"%ComSpec%" /d /v:off /c "bootstrap.bat --from-run"
exit /b %errorlevel%
