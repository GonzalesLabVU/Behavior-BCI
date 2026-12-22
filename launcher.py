import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

# ---------------------------
# CONFIGURATION
# ---------------------------

ROOT = Path(__file__).resolve().parent
SKETCH = ROOT / "behavioral_controller"
PROFILE = SKETCH / "sketch.yaml"

PYTHON = sys.executable
OFFLINE = os.environ.get("BCI_OFFLINE") == "1"

BOARDS = {"arduino:avr:mega": "mega2560",
          "arduino:avr:uno": "uno"}

CHECK_PYSPIN = False

STAGE = "launcher.py"

DEFAULT_HELP = 'Fix the error(s), then double-click "run.bat"'
ONLINE_HELP = ('Reconnect to the internet, then double-click "run.bat"\n'
               'If it fails again, additional fixes are needed')
USB_HELP = ('Check the Arduino USB cable and make sure the Arduino Serial Monitor '
            'is closed in all open Arduino IDE windows\n'
            'If no session is running, double-click "run.bat" once\n'
            'If it fails again, additional fixes are needed')

# ---------------------------
# ERROR HANDLING
# ---------------------------

class Stopped(Exception):
    """
    Custom exception containing an error description and operator
    troubleshooting instructions
    """
    def __init__(self, reason, action=DEFAULT_HELP):
        super().__init__(reason)
        self.action = action


def stage(description):
    """
    Record the currently executing initialization stage for
    diagnostic reporting
    """
    global STAGE

    STAGE = description
    print(f"\n[{STAGE}]", flush=True)


def pause_console():
    """
    Keep the training console open until the operator
    acknowledges completion or an error by pressing Enter
    """
    if os.name == "nt" and os.getenv("BCI_WORK"):
        import msvcrt

        print("Press Enter to continue . . .", flush=True)

        while True:
            key = msvcrt.getwch()

            if key in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue

            if key == "\r":
                break

        print()

# ---------------------------
# SUBPROCESS HELPERS
# ---------------------------

def execute(*args, limit=300):
    """
    Execute setup commands and capture their output
    """
    try:
        return subprocess.run([str(a) for a in args],
                              cwd=ROOT,
                              stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,
                              text=True,
                              errors="replace",
                              timeout=limit)
    except subprocess.TimeoutExpired as e:
        raise Stopped(f"{Path(args[0]).name} did not finish within {limit} seconds") from e
    except OSError as e:
        raise Stopped(f"Windows could not start {Path(args[0]).name}: {e}") from e


def failure(result, reason, action=DEFAULT_HELP):
    """
    Extract relevant diagnostic output and raise an
    operator-readable error
    """
    lines = result.stdout.strip().splitlines()
    first = next((s for s in lines
                  if re.search(r"fatal error:|error:|\.ino:\d+", s, re.I)),
                  "")

    if first and first not in lines[-6:]:
        print(first[:280])

    for line in lines[-6:]:
        print(line[:280])

    raise Stopped(f"{reason} (exit {result.returncode})", action)


def require(*args, reason, action=DEFAULT_HELP, limit=300):
    """
    Ensure that a required external command completed successfully
    """
    result = execute(*args, limit=limit)

    if result.returncode:
        failure(result, reason, action)

    return result.stdout


# ---------------------------
# PYTHON DEPENDENCY MANAGEMENT
# ---------------------------

def pip(*args, reason):
    """
    Execute pip through the current virtual environment's
    Python interpreter
    """
    return require(PYTHON, "-m", "pip", "--disable-pip-version-check", "--no-input", *args,
                   reason=reason,
                   action=ONLINE_HELP if OFFLINE else DEFAULT_HELP,
                   limit=600)


def dependencies():
    """
    Configure and validate all Python package dependencies
    """
    stage("requirements.txt - Python packages")

    if not (ROOT / "requirements.txt").is_file():
        raise Stopped('"requirements.txt" is missing from the project folder')

    if OFFLINE:
        pip("install", "--dry-run", "--no-index", "--no-deps", "-r", "requirements.txt",
            reason="The installed packages do not match the offline requirements")
    else:
        pip("install", "--upgrade", "pip",
            reason="The Python package installer could not update")
        pip("install", "-r", "requirements.txt",
            reason="Python could not install the packages in requirements.txt")

    pip("check",
        reason="An installed Python package is missing a compatible dependency")

    if not CHECK_PYSPIN:
        print("PySpin startup validation is disabled")
        return

    stage("PySpin - camera software")

    probe = execute(PYTHON, "-c", "import PySpin")

    if not probe.returncode:
        return

    if "No module named 'PySpin'" not in probe.stdout:
        failure(probe,
                "Camera software is installed but cannot be loaded")

    wheels = list(ROOT.glob("spinnaker_python-*-cp312-cp312-win_amd64.whl"))

    if len(wheels) != 1:
        raise Stopped("PySpin is missing or incompatible")

    pip("install", "--no-index", wheels[0],
        reason="The local camera package could not be installed")

    require(PYTHON, "-c", "import PySpin",
            reason="The installed camera software cannot be loaded")

# ---------------------------
# ARDUINO CLI INITIALIZATION
# ---------------------------

def arduino_cli():
    """
    Verify Arduino CLI installation, or install it using
    winget if missing
    """
    stage("Arduino CLI - installation")

    cli = shutil.which("arduino-cli")
    if not cli:
        if OFFLINE:
            raise Stopped("Arduino software is missing on this computer",
                          ONLINE_HELP)

        require("winget", "install", "--id", "ArduinoSA.CLI", "-e", "--source", "winget", "--accept-package-agreements", "--accept-source-agreements",
                reason="Windows could not install Arduino CLI")

        cli = shutil.which("arduino-cli")

        for key, rel in [("ProgramFiles", "Arduino CLI"), ("LOCALAPPDATA", "Microsoft/WinGet/Links")]:
            if not cli and key in os.environ:
                cli = shutil.which(str(Path(os.environ[key]) / rel / "arduino-cli.exe"))

        if not cli:
            raise Stopped('Windows cannot find Arduino CLI\n\n'
                          'Close this window, then double-click "run.bat"\n'
                          'If it still fails, additional fixes are needed')

    config = Path(os.environ["LOCALAPPDATA"]) / "Arduino15" / "arduino-cli.yaml"
    if not config.exists():
        require(cli, "config", "init",
                reason="Arduino CLI could not create its configuration")

    cores = require(cli, "core", "list",
                    reason="Arduino CLI could not list installed board software")

    if not re.search(r"(?m)^\s*arduino:avr\s", cores):
        if OFFLINE:
            raise Stopped("Arduino AVR board software is missing", ONLINE_HELP)

        require(cli, "core", "update-index",
                reason="Arduino board downloads are unavailable")
        require(cli, "core", "install", "arduino:avr",
                reason="Arduino AVR installation failed")

    return cli

# ---------------------------
# ARDUINO LIBRARY MANAGEMENT
# ---------------------------

def library_specs(text):
    """
    Parse Arduino libraries as defined in "sketch.yaml"
    """
    depth = None
    found = dict()

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line:
            continue

        indent = len(line) - len(line.lstrip())
        line = line.strip()

        if line == "libraries:":
            depth = indent
            continue

        if depth is None:
            continue

        if indent <= depth:
            depth = None
            continue

        if not line.startswith("- "):
            continue

        entry = line[2:].strip()

        if entry.startswith("dir:"):
            continue

        entry = entry.removeprefix("dependency:").strip().strip("'\"")
        match = re.fullmatch(r"(.+?)\s+\(([^)]+)\)", entry)

        name, version = match.groups() if match else (entry, None)

        if not name or name.startswith("-"):
            raise Stopped(f'Invalid library entry in "sketch.yaml": {entry}')

        if found.get(name) and version and found[name] != version:
            raise Stopped(f'"sketch.yaml" requests conflicting versions of {name}')

        found[name] = version or found.get(name)

    return found


def load_json(output):
    """
    Parse JSON outputs from Arduino CLI operations
    """
    try:
        return json.loads(output)
    except ValueError as e:
        raise Stopped("Arduino CLI returned an unreadable list; check the CLI version") from e


def libraries(cli):
    """
    Validate and install required Arduino libraries as defined
    in "sketch.yaml"
    """
    stage("behavioral_controller/sketch.yaml - Arduino libraries")

    ino = SKETCH / "behavioral_controller.ino"

    if not PROFILE.is_file() or not ino.is_file():
        missing = PROFILE if not PROFILE.is_file() else ino

        raise Stopped(f'{missing.name} is missing from "behavioral_controller/"')

    wanted = library_specs(PROFILE.read_text(encoding="utf-8-sig"))
    if not wanted:
        return

    data = load_json(require(cli, "lib", "list", "--format", "json",
                             reason="Arduino CLI could not list libraries"))

    installed = dict()
    rows = data if isinstance(data, list) else data.get("installed_libraries") or []

    for row in rows:
        library = row.get("library", row)

        installed[library["name"].casefold()] = library.get("version")

    missing = [f"{name}@{version}" if version else name
               for name, version in wanted.items()
               if name.casefold() not in installed or (version and installed[name.casefold()] != version)]

    if missing and OFFLINE:
        raise Stopped("Missing Arduino libraries: " + ", ".join(missing), ONLINE_HELP)

    if missing:
        require(cli, "lib", "update-index",
                reason="The Arduino library list could not update")

    for spec in missing:
        require(cli, "lib", "install", spec,
                reason=f"Arduino library {spec} could not be installed")

# ---------------------------
# ARDUINO BOARD DETECTION
# ---------------------------

def board(cli):
    """
    Detect, register, and validate the connected Arduino board
    """
    stage("Arduino USB connection")

    result = execute(cli, "board", "list", "--format", "json", limit=45)

    matches = set()

    if not result.returncode:
        try:
            obj = json.loads(result.stdout)
            rows = (obj if isinstance(obj, list)
                    else (obj.get("detected_ports") or obj.get("ports") or []))

            for row in rows:
                port = (row.get("port") or row).get("address", "")

                for item in row.get("matching_boards") or []:
                    fqbn = item.get("fqbn")

                    if port and fqbn in BOARDS:
                        matches.add((port, fqbn))
        except (ValueError, TypeError, AttributeError):
            matches.clear()

    if not matches:
        listing = require(cli, "board", "list", limit=45,
                          reason="Arduino USB search failed",
                          action=USB_HELP)

        for line in listing.splitlines():
            tokens = line.split()

            for name in BOARDS.keys() & set(tokens):
                matches.add((tokens[0], name))

    if not matches:
        raise Stopped("No supported Arduino Mega/Uno was detected", USB_HELP)

    if len(matches) != 1:
        raise Stopped("More than one compatible board was detected")

    port, name = matches.pop()

    return port, BOARDS[name]

# ---------------------------
# ARDUINO COMPILE/UPLOAD
# ---------------------------

def firmware(cli, port, profile):
    """
    Compile and upload the "behavioral_controller/" Arduino
    sketch folder
    """
    stage(f'"behavioral_controller.ino" - compile {profile} for {port}')

    for attempt in range(2):
        result = execute(cli, "compile", "--profile", profile, SKETCH)

        if not result.returncode:
            break

        if not attempt and not OFFLINE and re.search(r"fatal error:\s*Servo\.h: No such file", result.stdout):
            require(cli, "lib", "install", "Servo",
                    reason="Arduino Servo library installation failed")

            continue

        failure(result, "Arduino code could not compile",
                ONLINE_HELP if OFFLINE and "No such file" in result.stdout else DEFAULT_HELP)

    stage(f"Arduino upload - {port}, profile {profile}")

    require(cli, "upload", "--port", port, "--profile", profile, SKETCH,
            reason="Firmware upload failed",
            action=USB_HELP)

    time.sleep(0.5)

# ---------------------------
# MAIN
# ---------------------------

def main():
    """
    Top-level launcher workflow
    """
    os.chdir(ROOT)

    if sys.version_info[:2] != (3, 12) or Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise Stopped('The wrong Python environment was selected\n'
                      'Close this window and double-click "run.bat"')

    if OFFLINE:
        print("OFFLINE: cloud features disabled, local saving active")

    stage('"behavioral_master.py" - program check')

    source = ROOT / "behavioral_master.py"
    compile(source.read_bytes(), str(source), "exec")

    dependencies()

    cli = arduino_cli()
    libraries(cli)
    firmware(cli, *board(cli))

    stage('"behavioral_master.py" - training')

    previous_handler = signal.signal(signal.SIGINT, lambda signum, frame: None)

    try:
        code = subprocess.run([PYTHON, "-m", "behavioral_master"], cwd=ROOT).returncode
    finally:
        signal.signal(signal.SIGINT, previous_handler)

    if code:
        raise Stopped(f'The training program stopped with exit code {code},'
                        'Do not repeat this session; check saved data before reopening "run.bat"')


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as e:
        if not isinstance(e, Stopped):
            traceback.print_exc()

        print("\nTRAINING STOPPED | ", STAGE)
        print("Rig:", os.getenv("COMPUTERNAME", "?"),
              "| Version:", os.getenv("BCI_REV", "?"))
        print("Problem:", str(e) or type(e).__name__)
        print("Next:", getattr(e, "action", DEFAULT_HELP))

        if os.getenv("BCI_WORK"):
            (Path(os.environ["BCI_WORK"]) / "explained").touch()

        print()
        pause_console()
        sys.exit(1)
    else:
        print()
        print("Training program finished. You may close this window")
        print()
        pause_console()
