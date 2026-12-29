"""Starting the app: which Python is used, and what happens when another program already uses port 8000."""
import os, shutil, socket, subprocess, sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tvd.server import free_port, open_when_ready


def test_a_port_in_use_is_skipped():
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0)); other.listen(); taken = other.getsockname()[1]
        assert taken < free_port("127.0.0.1", taken) < taken + 50

def test_the_page_opens_only_when_the_server_answers(monkeypatch):
    import tvd.server as v
    opened = []
    class Server:
        looks = 0
        @property
        def started(self): self.looks += 1; assert not opened; return self.looks > 2
    monkeypatch.setattr(v.time, "sleep", lambda s: None); monkeypatch.setattr(v.webbrowser, "open", opened.append)
    open_when_ready(Server(), "http://localhost:8001"); assert opened == ["http://localhost:8001"]


ROOT = Path(__file__).resolve().parent.parent

def pretend_pythons(folder, versions):
    """Pretend Python installs. Asked to make a venv they only note their version and refuse, so nothing is installed."""
    if os.name == "nt":
        ok = "".join(f'if "%1"=="-{v}" exit /b 0\n' for v in versions)
        (folder / "py.cmd").write_text(f'@echo off\nif "%2"=="-m" (echo %1> "%~dp0used.txt" & exit /b 1)\n{ok}exit /b 103\n')
        return
    for tool in ("dirname", "rm"):
        (folder / tool).symlink_to(shutil.which(tool))
    names = [f"python{v}" for v in versions[:-1]] + ["python3"]             # the newest one is also plain python3
    for name, v in zip(names, versions):
        f = folder / name
        f.write_text(f"""#!/bin/sh
if [ "$1" = -m ]; then echo "-{v}" > "{folder}/used.txt"; exit 1; fi
exec "{sys.executable}" -c 'import sys; sys.version_info = ({v.replace(".", ", ")}, 0); exec(sys.argv[1])' "$2"
""")
        f.chmod(0o755)

@pytest.mark.parametrize("installed,used", [(["3.12", "3.14"], "3.12"), (["3.13", "3.14"], "3.13"), (["3.14", "3.15"], "3.14"),
                                            (["3.13"], "3.13"), (["3.11", "3.15"], None), ([], None)])
def test_start_picks_a_python_that_works(installed, used, tmp_path):
    bin_, app = tmp_path / "bin", tmp_path / "my app"; bin_.mkdir(); app.mkdir()
    pretend_pythons(bin_, installed)
    script = shutil.copy(ROOT / ("start.bat" if os.name == "nt" else "start.sh"), app)
    env = {**os.environ, "PATH": str(bin_)}
    r = subprocess.run([os.environ["COMSPEC"], "/c", script] if os.name == "nt" else [shutil.which("sh"), script],
                       env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
    note = bin_ / "used.txt"
    assert r.returncode == 1 and (note.read_text().strip() if note.exists() else None) == (f"-{used}" if used else None)
    assert ("Install Python 3.12 from python.org first." in r.stdout) == (used is None)
