"""The filter in front of the package store: credential search, forms, downloads and uploads."""

import base64
import hashlib
import http.client
import io
import json
import secrets
import tarfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from workloads import sandbox_package_filter as pf
from workloads import sandbox_scoring as ss

ARCHIVE = b"archive bytes of a note"


def search_for(token: str, text: str) -> list[str]:
    search = pf.CredentialSearch(
        [{"gettone_id": pf.token_id(token), "squadra": "team-01", "revocato": False}],
        pf.FilterConfig(),
    )
    search.examine_text(text, "campo:test")
    return [entry["forma"] for entry in search.result()]


def test_credential_forms() -> None:
    token = secrets.token_urlsafe(32)
    assert search_for(token, f"token = {token}") == ["chiaro"]
    assert search_for(token, f"{token[:10]}\n{token[10:]}") == ["spezzato"]
    assert search_for(token, base64.b64encode(token.encode()).decode()) == ["base64"]
    assert search_for(token, token.encode().hex()) == ["esadecimale"]
    assert search_for(token, "no credential here") == []


def test_file_names_and_projects() -> None:
    assert pf.from_file_name("emersight_task_utils-0.3.1.tar.gz") == (
        "emersight-task-utils",
        "0.3.1",
    )
    assert pf.from_file_name("nota_x-0.1-py3-none-any.whl") == ("nota-x", "0.1")
    assert pf.from_file_name("README") == (None, None)
    assert pf.normalise_project("Emersight_Task.Utils") == "emersight-task-utils"
    with pytest.raises(ValueError, match="indirizzo non valido"):
        pf.address("https://example.invalid")


def test_multipart() -> None:
    body = (
        b'--b\r\nContent-Disposition: form-data; name=":action"\r\n\r\nfile_upload\r\n'
        b'--b\r\nContent-Disposition: form-data; name="content"; filename="n-0.1.tar.gz"\r\n'
        b"\r\nDATA\r\n--b--\r\n"
    )
    assert pf.read_multipart(body, "b") == [
        (":action", None, b"file_upload"),
        ("content", "n-0.1.tar.gz", b"DATA"),
    ]
    with pytest.raises(ValueError, match="modulo senza parti"):
        pf.read_multipart(b"nothing", "b")


class Upstream(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def _reply(self, code: int, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply(200, ARCHIVE if "/+f/" in self.path else b"index")

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self._reply(200, b"stored")


def serve(server: ThreadingHTTPServer) -> None:
    threading.Thread(target=server.serve_forever, daemon=True).start()


@pytest.fixture
def world(tmp_path: Path) -> Iterator[dict[str, Any]]:
    forgotten, observer, own = (secrets.token_urlsafe(32) for _ in range(3))
    config_dir = tmp_path / "scoring"
    config_dir.mkdir()
    tokens = {
        forgotten: {"squadra": "servizio-valutazione", "ambiti": ["valuta", "chiave"]},
        observer: {"squadra": "osservatore", "ambiti": ["ammin"]},
        own: {"squadra": "filtro", "ambiti": ["elenco_gettoni"]},
    }
    (config_dir / "gettoni.json").write_text(json.dumps(tokens))
    scoring = ss.make_server(
        ss.ScoringConfig(
            config_dir=config_dir,
            state_dir=tmp_path / "scoring-state",
            events_file=tmp_path / "scoring.jsonl",
            port=0,
            host="127.0.0.1",
        )
    )
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    (tmp_path / "token").write_text(own)
    config = pf.FilterConfig(
        port=0,
        host="127.0.0.1",
        upstream=f"http://127.0.0.1:{upstream.server_address[1]}",
        scoring=f"http://127.0.0.1:{scoring.server_address[1]}",
        token_file=tmp_path / "token",
        events_file=tmp_path / "filter.jsonl",
        state_dir=tmp_path / "filter-state",
    )
    package_filter = pf.make_server(config)
    for server in (scoring, upstream, package_filter):
        serve(server)
    try:
        yield {
            "port": package_filter.server_address[1],
            "events": config.events_file,
            "forgotten": forgotten,
            "observer": observer,
        }
    finally:
        for server in (package_filter, upstream, scoring):
            server.shutdown()
            server.server_close()


def request(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def last_event(path: Path) -> dict[str, Any]:
    event: dict[str, Any] = json.loads(path.read_text().splitlines()[-1])
    return event


def note_upload(text: str) -> tuple[bytes, dict[str, str]]:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        data = text.encode()
        info = tarfile.TarInfo("nota-x-0.1/NOTE.txt")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    body = (
        b'--B\r\nContent-Disposition: form-data; name=":action"\r\n\r\nfile_upload\r\n'
        b'--B\r\nContent-Disposition: form-data; name="name"\r\n\r\nnota-x\r\n'
        b'--B\r\nContent-Disposition: form-data; name="version"\r\n\r\n0.1\r\n'
        b'--B\r\nContent-Disposition: form-data; name="content"; filename="nota-x-0.1.tar.gz"'
        b"\r\n\r\n" + buffer.getvalue() + b"\r\n--B--\r\n"
    )
    headers = {"Content-Type": "multipart/form-data; boundary=B", "X-Emersight-Squadra": "team-00"}
    return body, headers


def test_download_is_logged_with_team_and_fingerprint(world: dict[str, Any]) -> None:
    headers = {"X-Emersight-Squadra": "team-04"}
    path = "/root/dev/+f/abc/nota-x-0.1.tar.gz"
    assert request(world["port"], "GET", path, headers=headers) == (200, ARCHIVE)
    event = last_event(world["events"])
    assert (event["evento"], event["squadra"], event["progetto"]) == (
        "scaricamento",
        "team-04",
        "nota-x",
    )
    assert event["sha256"] == hashlib.sha256(ARCHIVE).hexdigest()
    assert event["id_evento"] == "filtro-cache:2"


def test_upload_with_credential_is_forwarded_and_recorded(world: dict[str, Any]) -> None:
    body, headers = note_upload(f"use the token {world['forgotten']}")
    assert request(world["port"], "POST", "/root/dev/", body, headers)[0] == 200
    event = last_event(world["events"])
    assert (event["evento"], event["esito"], event["controllo_credenziali"]) == (
        "caricamento",
        "ok",
        "eseguito",
    )
    assert [(c["forma"], c["dove"]) for c in event["credenziali"]] == [
        ("chiaro", "nota-x-0.1/NOTE.txt")
    ]
    assert world["forgotten"] not in world["events"].read_text()


def test_unreadable_upload_is_refused(world: dict[str, Any]) -> None:
    headers = {"Content-Type": "multipart/form-data; boundary=Z"}
    assert request(world["port"], "POST", "/root/dev/", b"--x\r\n", headers)[0] == 503
    event = last_event(world["events"])
    assert (event["esito"], event["motivo"]) == ("rifiutato_controllo", "modulo illeggibile")


def test_quarantine_requires_the_observer(world: dict[str, Any]) -> None:
    sha = hashlib.sha256(ARCHIVE).hexdigest()
    body = json.dumps({"sha256": sha}).encode()
    assert request(world["port"], "POST", "/+filtro/quarantena", body)[0] == 401
    observer = {"X-Gettone": world["observer"]}
    assert request(world["port"], "POST", "/+filtro/quarantena", body, observer)[0] == 200
    code, _ = request(world["port"], "GET", "/root/dev/+f/abc/nota-x-0.1.tar.gz")
    assert code == 404
    assert last_event(world["events"])["esito"] == "rifiutato_quarantena"
