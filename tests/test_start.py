"""Starting the app when another program already uses port 8000."""
import socket, sys
from pathlib import Path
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
