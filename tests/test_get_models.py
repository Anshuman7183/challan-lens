"""The model download, tried against a small server on this computer. Nothing is fetched from the internet."""
import hashlib, socket, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import scripts.get_models as gm
from scripts.get_models import FILES, get_all

GOOD = bytes(range(256)) * 9000         # 2.3 MB, so it arrives in more than one block
FILE = {"m.onnx": hashlib.sha256(GOOD).hexdigest()}


@pytest.fixture
def server():
    """Set server.body to what it should send. server.asked lists every request it got.
    server.says is a false size it announces, for the first server.breaks requests."""
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            s = self.server; s.asked.append(self.path)
            if s.body is None:
                return self.send_error(404)
            self.send_response(200); self.send_header("Content-Length", str(s.says if s.says and len(s.asked) <= s.breaks else len(s.body))); self.end_headers()
            self.wfile.write(s.body)
        def log_message(self, *a): pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.body, s.says, s.breaks, s.asked, s.url = GOOD, None, 99, [], f"http://127.0.0.1:{s.server_port}"
    threading.Thread(target=s.serve_forever, args=(0.01,), daemon=True).start()
    yield s
    s.shutdown(); s.server_close()


def names(folder): return sorted(p.name for p in folder.iterdir())

def test_good_file_is_downloaded(server, tmp_path):
    assert get_all(tmp_path / "models", server.url, FILE)              # the folder does not exist yet
    assert (tmp_path / "models" / "m.onnx").read_bytes() == GOOD and names(tmp_path / "models") == ["m.onnx"]

def test_wrong_download_is_deleted(server, tmp_path, capsys):
    server.body = b"not the model"
    assert not get_all(tmp_path, server.url, FILE)
    assert names(tmp_path) == [] and "not the expected one" in capsys.readouterr().out

def test_correct_file_is_not_downloaded_again(server, tmp_path):
    (tmp_path / "m.onnx").write_bytes(GOOD)
    assert get_all(tmp_path, server.url, FILE) and server.asked == []

def test_damaged_file_is_replaced(server, tmp_path, capsys):
    (tmp_path / "m.onnx").write_bytes(GOOD[:-1])
    assert get_all(tmp_path, server.url, FILE) and server.asked == ["/m.onnx"]
    assert (tmp_path / "m.onnx").read_bytes() == GOOD and "damaged" in capsys.readouterr().out

def test_no_connection(tmp_path, capsys):
    with socket.socket() as s:                                         # a port where nothing is listening
        s.bind(("127.0.0.1", 0)); url = f"http://127.0.0.1:{s.getsockname()[1]}"
        assert not get_all(tmp_path, url, FILE)
    assert names(tmp_path) == [] and "Check the internet connection" in capsys.readouterr().out

def test_no_connection_is_fine_when_the_files_are_there(tmp_path):
    (tmp_path / "m.onnx").write_bytes(GOOD)
    assert get_all(tmp_path, "http://127.0.0.1:1", FILE)

def test_connection_that_breaks_halfway(server, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(gm, "WAIT", 0)
    server.says = len(GOOD) + 1000                                     # promises more than it sends
    assert not get_all(tmp_path, server.url, FILE) and len(server.asked) == 3
    assert names(tmp_path) == [] and "Check the internet connection" in capsys.readouterr().out

def test_connection_that_breaks_once_is_tried_again(server, tmp_path, monkeypatch):
    monkeypatch.setattr(gm, "WAIT", 0)
    server.says, server.breaks = len(GOOD) + 1000, 1
    assert get_all(tmp_path, server.url, FILE) and len(server.asked) == 2
    assert (tmp_path / "m.onnx").read_bytes() == GOOD and names(tmp_path) == ["m.onnx"]

def test_file_missing_on_the_server(server, tmp_path, capsys):
    server.body = None
    assert not get_all(tmp_path, server.url, FILE) and "error 404" in capsys.readouterr().out

def test_one_bad_file_does_not_stop_the_others(server, tmp_path):
    assert not get_all(tmp_path, server.url, {"bad.onnx": "0" * 64, **FILE}) and names(tmp_path) == ["m.onnx"]

def test_every_file_comes_from_the_release_that_has_it(server, tmp_path, monkeypatch):
    monkeypatch.setattr(gm, "RELEASES", server.url); sha = FILE["m.onnx"]
    assert get_all(tmp_path, files={"plate_ocr.onnx": sha, "features.onnx": sha})
    assert server.asked == ["/models-v2/plate_ocr.onnx", "/models-v1/features.onnx"]

def test_the_list_has_the_four_models():
    assert sorted(FILES) == ["features.onnx", "plate_finder.onnx", "plate_ocr.onnx", "road_users.onnx"]
    assert all(len(v) == 64 for v in FILES.values())
