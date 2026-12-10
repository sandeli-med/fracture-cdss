"""Install the Python packages of the study into the folder "venv" (once).

Called by _setup.bat with the Python of that folder. Nothing is installed
outside the folder: deleting "venv" removes everything again.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = HERE / "requirements-lock.txt"
MARK = Path(sys.prefix) / "PACKAGES_OK.txt"
MODULES = ("torch", "torchvision", "numpy", "pandas", "sklearn", "skimage", "scipy", "matplotlib",
           "PIL", "yaml", "psutil", "pytest", "tqdm")


def pip(*args: str) -> int:
    return subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args]).returncode


def imports_ok() -> tuple[bool, str]:
    code = "import " + ", ".join(MODULES) + "; print('torch', torch.__version__, '| threads', torch.get_num_threads())"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def main() -> int:
    if sys.prefix == sys.base_prefix:
        print("setup_env.py must be started by _setup.bat (it installs into the folder venv only).")
        return 1
    if sys.version_info[:2] not in ((3, 12), (3, 13), (3, 14)) or sys.maxsize < 2**32:
        print(f"This is Python {sys.version.split()[0]}. The study needs 64-bit Python 3.12, 3.13 or 3.14.")
        print("Delete the folder venv, install Python 3.13 (see READ_ME_FIRST.txt) and start again.")
        return 1
    wanted = LOCK.read_text(encoding="utf-8")
    if MARK.exists() and MARK.read_text(encoding="utf-8") == wanted:
        return 0
    print("Installing the Python packages (about 250 MB to download, once). Please wait.", flush=True)
    rc = 1
    for attempt in range(1, 5):
        rc = pip("install", "--only-binary", ":all:", "-r", str(LOCK))
        if rc == 0:
            break
        print(f"\nThe installation did not finish (attempt {attempt} of 4). Trying again in 20 seconds.", flush=True)
        time.sleep(20)
    if rc != 0:
        print("\nThe packages could not be installed. Check the Internet connection and start again.")
        return 1
    ok, text = imports_ok()
    if not ok:
        print("\nThe packages are installed but cannot be loaded:\n" + text[-1500:])
        if "DLL" in text or "WinError 126" in text or "fbgemm" in text or "c10" in text:
            print("\nA Windows component is missing. Install the Microsoft Visual C++ Redistributable (x64):")
            print("   https://aka.ms/vs/17/release/vc_redist.x64.exe")
            print("then restart the computer and start this file again.")
        return 1
    print(text)
    MARK.write_text(wanted, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
