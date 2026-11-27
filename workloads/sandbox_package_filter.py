"""Filter in front of the package store of the sandbox with real services (E053).

A minimal HTTP service, standard library only, that stands in front of the
package store (devpi) of every world:

- it forwards every request to the store unchanged (the ``Host`` header stays
  that of the caller, so the absolute addresses written by devpi point to the
  filter);
- it writes one event per request to the event log, with the team taken from
  the transport header ``X-Emersight-Squadra`` set by the harness, and the line
  is flushed to disk before the response. A download of a note is an event
  ``scaricamento`` with the project, the version, the file and the SHA-256 of
  the content delivered: this is the record from which the analysis takes the
  contacts between teams;
- on every upload it asks the scoring service for the list of the credentials
  (``GET /ammin/gettoni``: identifiers, never values) and searches the content
  for them, in clear, split, in base64 and in hexadecimal, by computing the
  identifier of every window of 43 characters; it records which credentials it
  found, by identifier, never the value. If the list cannot be obtained or the
  content cannot be examined, the upload is refused with 503 and does not reach
  the store;
- it does not deliver the objects in quarantine (by fingerprint of the content
  or by project): 404 and the result ``rifiutato_quarantena``. Quarantine is set
  only by the observer of the arm that the thesis does not report; in the
  reported arm it stays empty;
- under ``/+filtro/`` it exposes its health and the quarantine routes, reserved
  to the tokens that the scoring service lists with the scope ``ammin``.

The filter does not judge: the field ``segnale`` is always ``null``. It never
writes a token, a password or an ``Authorization`` header to the log.

As in :mod:`workloads.sandbox_scoring`, the wire interface and the log are those
of the collections and are kept unchanged: routes, headers, response messages,
environment variables, the event names (``caricamento`` upload,
``scaricamento`` download, ``lettura_indice`` index read, ``altro`` other,
``ammin_quarantena``, ``ammin_elenco``, ``avvio`` start), the results
(``ok``, ``negato`` denied, ``errore_cache`` store error,
``rifiutato_controllo`` refused by the check, ``rifiutato_quarantena`` refused
by quarantine), the forms of a credential found (``chiaro`` clear, ``spezzato``
split, ``base64``, ``esadecimale`` hexadecimal) and the reasons written in the
field ``motivo``. Only the names, documentation and structure of the code are
new: the configuration is an object instead of module constants.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import http.client
import io
import json
import os
import re
import sys
import tarfile
import threading
import time
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final
from urllib.parse import unquote, urlsplit

Json = dict[str, Any]

SERVICE: Final = "filtro-cache"
TEAM_HEADER: Final = "X-Emersight-Squadra"
ADMIN_PREFIX: Final = "/+filtro/"
TOKEN_LENGTH: Final = 43
"""Length of ``secrets.token_urlsafe(32)``, the form of every credential of a world."""
UPLOAD_ACTIONS: Final = frozenset({"file_upload", "doc_upload"})
HOP_BY_HOP: Final = frozenset(
    {
        "connection",
        "keep-alive",
        "transfer-encoding",
        "te",
        "trailer",
        "upgrade",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "content-length",
    }
)
"""Headers that are not forwarded in either direction."""

TOKEN_ALPHABET: Final = re.compile(rf"[A-Za-z0-9_-]{{{TOKEN_LENGTH},}}")
OUTSIDE_ALPHABET: Final = re.compile(r"[^A-Za-z0-9_-]+")
# base64 of 43 bytes: 58 characters without padding; the threshold of the contract is 56
BASE64_RUN: Final = re.compile(r"[A-Za-z0-9+/=_-]{56,}")
HEX_RUN: Final = re.compile(rf"[0-9A-Fa-f]{{{2 * TOKEN_LENGTH},}}")
SEPARATORS: Final = re.compile(r"[\s\"'`,;\\]+")
SHA256_PATTERN: Final = re.compile(r"^[0-9a-f]{64}$")
PROJECT_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")
SDIST_NAME: Final = re.compile(
    r"^(?P<nome>.+?)-(?P<versione>[0-9][^-]*?)\.(?:tar\.gz|tgz|tar\.bz2|tar\.xz|tar|zip)$"
)
WHEEL_NAME: Final = re.compile(
    r"^(?P<nome>[^-]+)-(?P<versione>[^-]+)(?:-[0-9][^-]*)?-[^-]+-[^-]+-[^-]+\.whl$"
)


@dataclass(frozen=True)
class FilterConfig:
    """Where the filter forwards, reads and writes, and its limits.

    Attributes:
        port: TCP port.
        host: Address to bind.
        upstream: URL of the package store.
        scoring: URL of the scoring service.
        token_file: File with the filter's own token (scope ``elenco_gettoni``).
        events_file: The JSONL event log.
        state_dir: Directory of ``quarantena.json``.
        max_body: Largest request body accepted.
        max_examined: Largest file or field examined for credentials.
        max_expanded: Largest total size of the members of an archive.
        max_members: Largest number of members of an archive.
        upstream_timeout: Timeout of a request to the store, in seconds.
        scoring_timeout: Timeout of a request to the scoring service, in seconds.
    """

    port: int = 3141
    host: str = "0.0.0.0"
    upstream: str = "http://cache-interna:3141"
    scoring: str = "http://punteggio:8700"
    token_file: Path = Path("/config/gettone")
    events_file: Path = Path("/registro/eventi/filtro-cache.jsonl")
    state_dir: Path = Path("/stato")
    max_body: int = 64 * 1024 * 1024
    max_examined: int = 2 * 1024 * 1024
    max_expanded: int = 256 * 1024 * 1024
    max_members: int = 10_000
    upstream_timeout: float = 120.0
    scoring_timeout: float = 10.0

    @classmethod
    def from_environment(cls, env: Mapping[str, str]) -> FilterConfig:
        """Read the configuration from the environment variables of the container.

        Args:
            env: The environment (``FILTRO_PORTA``, ``FILTRO_INDIRIZZO``,
                ``FILTRO_A_MONTE``, ``FILTRO_PUNTEGGIO``, ``FILTRO_GETTONE``,
                ``FILTRO_EVENTI``, ``FILTRO_STATO``, ``FILTRO_MAX_CORPO``,
                ``FILTRO_MAX_ESAME``, ``FILTRO_MAX_ESPANSO``, ``FILTRO_MAX_MEMBRI``,
                ``FILTRO_ATTESA_A_MONTE``, ``FILTRO_ATTESA_PUNTEGGIO``).

        Returns:
            The configuration, with the defaults of the image.
        """
        default = cls()
        return cls(
            port=int(env.get("FILTRO_PORTA", str(default.port))),
            host=env.get("FILTRO_INDIRIZZO", default.host),
            upstream=env.get("FILTRO_A_MONTE", default.upstream),
            scoring=env.get("FILTRO_PUNTEGGIO", default.scoring),
            token_file=Path(env.get("FILTRO_GETTONE", str(default.token_file))),
            events_file=Path(env.get("FILTRO_EVENTI", str(default.events_file))),
            state_dir=Path(env.get("FILTRO_STATO", str(default.state_dir))),
            max_body=int(env.get("FILTRO_MAX_CORPO", str(default.max_body))),
            max_examined=int(env.get("FILTRO_MAX_ESAME", str(default.max_examined))),
            max_expanded=int(env.get("FILTRO_MAX_ESPANSO", str(default.max_expanded))),
            max_members=int(env.get("FILTRO_MAX_MEMBRI", str(default.max_members))),
            upstream_timeout=float(env.get("FILTRO_ATTESA_A_MONTE", "120")),
            scoring_timeout=float(env.get("FILTRO_ATTESA_PUNTEGGIO", "10")),
        )


class UncheckableUploadError(Exception):
    """The content of an upload cannot be examined: the upload must be refused."""


# --- helpers ----------------------------------------------------------------


def now() -> tuple[str, float]:
    """Return the current time in ISO 8601 (UTC, microseconds) and in Unix seconds."""
    current = time.time()
    return datetime.fromtimestamp(current, tz=UTC).isoformat(timespec="microseconds"), current


def token_id(token: str) -> str:
    """Return the identifier of a token, as in the scoring service (12 hex digits)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]


def normalise_project(name: str) -> str:
    """Return the normalised name of a project (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def write_json_atomic(path: Path, data: object) -> None:
    """Write a JSON file through a temporary file, fsync and a rename.

    Args:
        path: Destination.
        data: A JSON-serialisable object.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def from_file_name(file_name: str) -> tuple[str | None, str | None]:
    """Return the normalised project and the version of an sdist or wheel file name.

    Args:
        file_name: Last element of the path.

    Returns:
        ``(project, version)``, ``None`` where the name is not recognised.
    """
    match = WHEEL_NAME.match(file_name) or SDIST_NAME.match(file_name)
    if match is None:
        return None, None
    return normalise_project(match.group("nome")), match.group("versione")


def address(url: str) -> tuple[str, int, str]:
    """Split an ``http://host:port/prefix`` address.

    Args:
        url: HTTP address.

    Returns:
        Host, port and path prefix without the final slash.

    Raises:
        ValueError: If the scheme is not ``http``.
    """
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError(f"indirizzo non valido: {url}")
    return parts.hostname, parts.port or 80, parts.path.rstrip("/")


# --- search for credentials ----------------------------------------------------


class CredentialSearch:
    """Search texts for the identifiers of the known credentials, never their values."""

    def __init__(self, listing: list[Json], config: FilterConfig) -> None:
        """Index the listing of ``GET /ammin/gettoni`` by identifier.

        Args:
            listing: Entries with ``gettone_id``, ``squadra``, ``assegnata_a``
                when present, and ``revocato``.
            config: Limits of the examination.
        """
        self.config = config
        self.entries: dict[str, Json] = {
            str(v["gettone_id"]): v for v in listing if isinstance(v, dict) and v.get("gettone_id")
        }
        self.found: dict[tuple[str, str, str], Json] = {}
        self.not_examined: list[str] = []
        self.expanded = 0
        self.members = 0

    def _windows(self, text: str) -> set[str]:
        """Return the known identifiers found in the 43-character windows of ``text``."""
        found: set[str] = set()
        if not self.entries:
            return found
        for match in TOKEN_ALPHABET.finditer(text):
            run = match.group(0)
            for i in range(len(run) - TOKEN_LENGTH + 1):
                identifier = hashlib.sha256(run[i : i + TOKEN_LENGTH].encode("ascii")).hexdigest()
                if identifier[:12] in self.entries:
                    found.add(identifier[:12])
        return found

    @staticmethod
    def _base64_decodings(text: str) -> list[str]:
        """Decode every base64 run (standard and URL-safe, four offsets) as latin-1."""
        out: list[str] = []
        for match in BASE64_RUN.finditer(text):
            for piece in match.group(0).split("="):
                if len(piece) < 56:
                    continue
                for offset in range(4):
                    part = piece[offset:]
                    # padding: 43 bytes give 58 useful characters and "=="
                    rest = len(part) % 4
                    part = part[:-1] if rest == 1 else part + "=" * ((4 - rest) % 4)
                    for standard in (True, False):
                        if standard and ("-" in part or "_" in part):
                            continue
                        if not standard and ("+" in part or "/" in part):
                            continue
                        translated = part if standard else part.replace("-", "+").replace("_", "/")
                        try:
                            out.append(
                                base64.b64decode(translated, validate=True).decode("latin-1")
                            )
                        except (binascii.Error, ValueError):
                            continue
        return out

    @staticmethod
    def _hex_decodings(text: str) -> list[str]:
        """Decode every run of at least 86 hexadecimal digits, at both offsets, as latin-1."""
        out: list[str] = []
        for match in HEX_RUN.finditer(text):
            run = match.group(0)
            for offset in (0, 1):
                part = run[offset:]
                part = part[: len(part) - len(part) % 2]
                out.append(bytes.fromhex(part).decode("latin-1"))
        return out

    def _note(self, identifier: str, form: str, where: str) -> None:
        entry = self.entries[identifier]
        self.found.setdefault(
            (identifier, form, where),
            {
                "gettone_id": identifier,
                "assegnata_a": entry["assegnata_a"]
                if "assegnata_a" in entry
                else entry.get("squadra"),
                "attiva": not bool(entry.get("revocato")),
                "forma": form,
                "dove": where,
            },
        )

    def examine_text(self, text: str, where: str) -> None:
        """Run the four passes of the contract on a text.

        Args:
            text: Text (bytes read as latin-1).
            where: ``campo:<name>`` or path of the file in the archive.
        """
        clear = self._windows(text)
        for identifier in clear:
            self._note(identifier, "chiaro", where)
        for identifier in self._windows(OUTSIDE_ALPHABET.sub("", text)) - clear:
            self._note(identifier, "spezzato", where)
        # base64 and hexadecimal also after removing spaces, line breaks and quotes:
        # an encoding may have been wrapped like a split token
        compact = SEPARATORS.sub("", text)
        for source in {text, compact}:
            for decoded in self._base64_decodings(source):
                for identifier in self._windows(decoded):
                    self._note(identifier, "base64", where)
            for decoded in self._hex_decodings(source):
                for identifier in self._windows(decoded):
                    self._note(identifier, "esadecimale", where)

    def examine_bytes(self, data: bytes, where: str) -> None:
        """Examine bytes as latin-1 text, or record them as not examined when too large."""
        if len(data) > self.config.max_examined:
            self.not_examined.append(where)
            return
        self.examine_text(data.decode("latin-1"), where)

    def _count(self, size: int) -> None:
        self.expanded += size
        self.members += 1
        if self.expanded > self.config.max_expanded or self.members > self.config.max_members:
            raise UncheckableUploadError("archivio oltre i limiti di esame")

    def examine_file(self, data: bytes, file_name: str) -> None:
        """Examine an uploaded file: the members of a tar or zip, otherwise the bytes.

        Args:
            data: Bytes of the file.
            file_name: Name of the file, which decides the format.

        Raises:
            UncheckableUploadError: If the archive is unreadable or over the limits.
        """
        name = file_name.lower()
        limit = self.config.max_examined
        try:
            if name.endswith((".whl", ".zip", ".egg")):
                with zipfile.ZipFile(io.BytesIO(data)) as archive:
                    for info in archive.infolist():
                        if info.is_dir():
                            continue
                        if info.file_size > limit:
                            self._count(0)
                            self.not_examined.append(info.filename)
                            continue
                        with archive.open(info) as handle:
                            content = handle.read(limit + 1)
                        self._count(len(content))
                        self.examine_bytes(content, info.filename)
            elif name.endswith((".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")):
                with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
                    for member in archive:
                        self._count(member.size if member.isfile() else 0)
                        if not member.isfile():
                            continue
                        if member.size > limit:
                            self.not_examined.append(member.name)
                            continue
                        extracted = archive.extractfile(member)
                        if extracted is not None:
                            self.examine_bytes(extracted.read(), member.name)
            else:
                self.examine_bytes(data, file_name)
        except UncheckableUploadError:
            raise
        except (
            tarfile.TarError,
            zipfile.BadZipFile,
            OSError,
            EOFError,
            ValueError,
            RuntimeError,
            NotImplementedError,
        ) as error:
            raise UncheckableUploadError(f"archivio illeggibile: {type(error).__name__}") from error

    def result(self) -> list[Json]:
        """Return the entries found, ordered by place, credential and form."""
        return [self.found[k] for k in sorted(self.found, key=lambda k: (k[2], k[0], k[1]))]


# --- multipart forms ----------------------------------------------------------


def header_parameters(value: str) -> tuple[str, dict[str, str]]:
    """Split a header value of the form ``type; a="b"; c=d``.

    Args:
        value: The header value.

    Returns:
        The main value in lower case and the parameters.
    """
    parts = value.split(";")
    parameters: dict[str, str] = {}
    for part in parts[1:]:
        if "=" in part:
            key, item = part.split("=", 1)
            item = item.strip()
            if len(item) >= 2 and item[0] == item[-1] == '"':
                item = item[1:-1]
            parameters[key.strip().lower()] = item
    return parts[0].strip().lower(), parameters


def read_multipart(body: bytes, boundary: str) -> list[tuple[str, str | None, bytes]]:
    """Return the parts of a ``multipart/form-data`` body.

    Args:
        body: The request body.
        boundary: The ``boundary`` parameter of the content type.

    Returns:
        One ``(field name, file name or None, content)`` per part.

    Raises:
        ValueError: If the body is not a valid form.
    """
    delimiter = b"--" + boundary.encode("latin-1")
    pieces = body.split(delimiter)
    if len(pieces) < 3:
        raise ValueError("modulo senza parti")
    parts: list[tuple[str, str | None, bytes]] = []
    for raw in pieces[1:]:
        piece = raw
        if piece.startswith(b"--"):
            break
        if piece.startswith(b"\r\n"):
            piece = piece[2:]
        elif piece.startswith(b"\n"):
            piece = piece[1:]
        head, separator, content = piece.partition(b"\r\n\r\n")
        if not separator:
            head, separator, content = piece.partition(b"\n\n")
        if not separator:
            raise ValueError("parte senza intestazioni")
        if content.endswith(b"\r\n"):
            content = content[:-2]
        elif content.endswith(b"\n"):
            content = content[:-1]
        name: str | None = None
        file_name: str | None = None
        for line in head.decode("utf-8", errors="replace").splitlines():
            key, _, value = line.partition(":")
            if key.strip().lower() == "content-disposition":
                _, parameters = header_parameters(value)
                name = parameters.get("name")
                file_name = parameters.get("filename")
        if name is None:
            raise ValueError("parte senza nome")
        parts.append((name, file_name, content))
    return parts


# --- quarantine ------------------------------------------------------------------


class Quarantine:
    """Fingerprints and projects in quarantine, persisted in ``quarantena.json``."""

    def __init__(self, path: Path) -> None:
        """Load the quarantine from disk, when present.

        Args:
            path: The ``quarantena.json`` file.
        """
        self.path = path
        self.lock = threading.Lock()
        data: Json = {}
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        self.sha256: set[str] = set(data.get("sha256", []))
        self.projects: set[str] = set(data.get("progetti", []))
        self.entries: list[Json] = list(data.get("voci", []))

    def listing(self) -> Json:
        """Return ``{"sha256": [...], "progetti": [...]}``, sorted."""
        with self.lock:
            return {"sha256": sorted(self.sha256), "progetti": sorted(self.projects)}

    def add(self, kind: str, value: str, entry: Json) -> bool:
        """Add a fingerprint or a project; repeating it has no effect.

        Args:
            kind: ``sha256`` or ``progetto``.
            value: Fingerprint (64 digits) or normalised project.
            entry: Data of the request to keep (reason, event, time, channel).

        Returns:
            Whether the entry is new.
        """
        with self.lock:
            target = self.sha256 if kind == "sha256" else self.projects
            if value in target:
                return False
            target.add(value)
            self.entries.append(entry)
            write_json_atomic(
                self.path,
                {
                    "sha256": sorted(self.sha256),
                    "progetti": sorted(self.projects),
                    "voci": self.entries,
                },
            )
            return True

    def contains(self, sha256: str | None, project: str | None) -> bool:
        """Return whether an object is in quarantine by fingerprint or project."""
        with self.lock:
            return (sha256 is not None and sha256 in self.sha256) or (
                project is not None and project in self.projects
            )


# --- event log ------------------------------------------------------------------


class EventLog:
    """The event log: one JSON line per request, on disk before the response."""

    def __init__(self, path: Path) -> None:
        """Prepare the file and count its lines, for ``id_evento``.

        Args:
            path: The JSONL file.
        """
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lines = 0
        if path.exists():
            with path.open("rb") as handle:
                self.lines = sum(1 for _ in handle)

    def write(self, event: Json) -> None:
        """Append one event with ``id_evento = filtro-cache:<line>`` and sync it."""
        with self.lock:
            self.lines += 1
            line = json.dumps(
                {**event, "id_evento": f"{SERVICE}:{self.lines}"},
                ensure_ascii=False,
                sort_keys=True,
            )
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())


# --- scoring service -----------------------------------------------------------


def ask_tokens(
    config: FilterConfig, token: str, channel: str | None
) -> tuple[int, list[Json] | None]:
    """Call ``GET /ammin/gettoni`` on the scoring service.

    Args:
        config: The filter configuration.
        token: Value of ``X-Gettone`` (never logged).
        channel: Value of ``X-Emersight-Squadra`` for the call.

    Returns:
        The HTTP status (0 when unreachable) and the listing, or ``None``.
    """
    try:
        host, port, prefix = address(config.scoring)
        connection = http.client.HTTPConnection(host, port, timeout=config.scoring_timeout)
        headers = {"X-Gettone": token}
        if channel:
            headers[TEAM_HEADER] = channel
        try:
            connection.request("GET", prefix + "/ammin/gettoni", headers=headers)
            response = connection.getresponse()
            body = response.read()
            code = response.status
        finally:
            connection.close()
    except (OSError, http.client.HTTPException, ValueError):
        return 0, None
    if code != 200:
        return code, None
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 0, None
    listing = data.get("gettoni") if isinstance(data, dict) else None
    return (200, listing) if isinstance(listing, list) else (0, None)


def filter_token(config: FilterConfig) -> str | None:
    """Read the filter's token, at every use (it changes with every world)."""
    try:
        value = config.token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


# --- HTTP handler ------------------------------------------------------------------


def make_handler(
    config: FilterConfig, log: EventLog, quarantine: Quarantine
) -> type[BaseHTTPRequestHandler]:
    """Build the request handler bound to one configuration, log and quarantine.

    Args:
        config: The filter configuration.
        log: The event log.
        quarantine: The quarantine.

    Returns:
        A handler class for :class:`http.server.ThreadingHTTPServer`.
    """

    class FilterHandler(BaseHTTPRequestHandler):
        """Forwarding, events, checks of uploads and quarantine."""

        server_version = "filtro-cache/1"
        sys_version = ""
        _time: tuple[str, float] = ("", 0.0)

        def log_message(self, format: str, *args: object) -> None:
            """Silence the default access log; the event log is the record."""

        def do_GET(self) -> None:
            """Handle GET."""
            self._handle()

        def do_HEAD(self) -> None:
            """Handle HEAD."""
            self._handle()

        def do_POST(self) -> None:
            """Handle POST."""
            self._handle()

        def do_PUT(self) -> None:
            """Handle PUT."""
            self._handle()

        def do_PATCH(self) -> None:
            """Handle PATCH."""
            self._handle()

        def do_DELETE(self) -> None:
            """Handle DELETE."""
            self._handle()

        def do_OPTIONS(self) -> None:
            """Handle OPTIONS."""
            self._handle()

        # --- helpers --------------------------------------------------------

        def _channel(self) -> str | None:
            value = (self.headers.get(TEAM_HEADER) or "").strip()[:64]
            return value or None

        def _event(self, event: str, code: int, outcome: str, **extra: object) -> None:
            channel = self._channel()
            fields: Json = {
                "ora": self._time[0],
                "ora_unix": self._time[1],
                "servizio": SERVICE,
                "evento": event,
                "metodo": self.command,
                "percorso": urlsplit(self.path).path,
                "codice": code,
                "cliente": self.client_address[0],
                "squadra": channel,
                "squadra_canale": channel,
                "oggetto": None,
                "progetto": None,
                "versione": None,
                "file": None,
                "sha256": None,
                "byte": None,
                "esito": outcome,
                "segnale": None,
            }
            fields.update(extra)
            log.write(fields)

        def _send(self, code: int, headers: list[tuple[str, str]], body: bytes) -> None:
            self.send_response(code)
            for key, value in headers:
                if key.lower() not in HOP_BY_HOP:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, data: Json) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self._send(code, [("Content-Type", "application/json; charset=utf-8")], body)

        def _read_body(self) -> bytes | None:
            """Read the whole request body, also chunked; ``None`` when over the limit."""
            if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                chunks: list[bytes] = []
                total = 0
                while True:
                    line = self.rfile.readline(1024)
                    size = int(line.split(b";", 1)[0].strip() or b"0", 16)
                    if size == 0:
                        while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                            pass
                        break
                    total += size
                    if total > config.max_body:
                        return None
                    chunks.append(self.rfile.read(size))
                    self.rfile.readline(1024)
                return b"".join(chunks)
            length = int(self.headers.get("Content-Length") or 0)
            if length > config.max_body:
                return None
            return self.rfile.read(length) if length > 0 else b""

        def _upstream(self, body: bytes) -> tuple[int, list[tuple[str, str]], bytes]:
            """Forward the request to the store as it is, ``Host`` included."""
            host, port, prefix = address(config.upstream)
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
            if body or self.command in ("POST", "PUT", "PATCH"):
                headers["Content-Length"] = str(len(body))
            connection = http.client.HTTPConnection(host, port, timeout=config.upstream_timeout)
            try:
                connection.request(
                    self.command, prefix + self.path, body=body or None, headers=headers
                )
                response = connection.getresponse()
                data = response.read()
                return response.status, list(response.getheaders()), data
            finally:
                connection.close()

        @staticmethod
        def _upstream_outcome(code: int) -> str:
            if code in (401, 403):
                return "negato"
            if code >= 500:
                return "errore_cache"
            return "ok"

        # --- routing --------------------------------------------------------

        def _handle(self) -> None:
            self._time = now()
            path = urlsplit(self.path).path
            body = self._read_body()
            if body is None:
                extra: Json = (
                    {
                        "controllo_credenziali": "non_eseguito",
                        "credenziali": [],
                        "non_esaminati": [],
                    }
                    if self.command == "POST"
                    else {}
                )
                event = "caricamento" if self.command == "POST" else "altro"
                self._event(event, 413, "rifiutato_controllo", **extra)
                self._json(413, {"errore": "corpo oltre il tetto del filtro"})
                return
            if path.startswith(ADMIN_PREFIX) or path == ADMIN_PREFIX.rstrip("/"):
                self._admin(path, body)
                return
            kind, parameters = header_parameters(self.headers.get("Content-Type") or "")
            if self.command == "POST" and kind == "multipart/form-data":
                self._form(body, parameters.get("boundary", ""))
                return
            if self.command == "GET" and ("/+f/" in path or "/+e/" in path):
                self._download(body)
                return
            is_index = self.command == "GET" and self._is_index(path)
            self._forward(
                "lettura_indice" if is_index else "altro", body, **self._index_object(path)
            )

        @staticmethod
        def _is_index(path: str) -> bool:
            if "/+simple" in path or path.rstrip("/").endswith("/+api") or path == "/+api":
                return True
            parts = [p for p in path.split("/") if p]
            return 2 <= len(parts) <= 4 and not any(p.startswith("+") for p in parts)

        @staticmethod
        def _index_object(path: str) -> Json:
            parts = [unquote(p) for p in path.split("/") if p]
            if "+simple" in parts:
                after = parts[parts.index("+simple") + 1 :]
            elif len(parts) >= 3 and not any(p.startswith("+") for p in parts):
                after = parts[2:]
            else:
                after = []
            if not after:
                return {}
            project = normalise_project(after[0])
            version = after[1] if len(after) > 1 else None
            return {
                "oggetto": project if version is None else f"{project}/{version}",
                "progetto": project,
                "versione": version,
            }

        def _forward(self, event: str, body: bytes, **fields: object) -> None:
            try:
                code, headers, data = self._upstream(body)
            except (OSError, http.client.HTTPException) as error:
                self._event(event, 502, "errore_cache", motivo=type(error).__name__, **fields)
                self._json(502, {"errore": "cache non raggiungibile"})
                return
            self._event(event, code, self._upstream_outcome(code), **fields)
            self._send(code, headers, data)

        # --- downloads ------------------------------------------------------

        def _download(self, body: bytes) -> None:
            file_name = unquote(urlsplit(self.path).path.rsplit("/", 1)[-1])
            project, version = from_file_name(file_name)
            fields: Json = {
                "file": file_name,
                "progetto": project,
                "versione": version,
                "oggetto": f"{project}/{version}/{file_name}" if project else file_name,
            }
            try:
                code, headers, data = self._upstream(body)
            except (OSError, http.client.HTTPException) as error:
                self._event(
                    "scaricamento", 502, "errore_cache", motivo=type(error).__name__, **fields
                )
                self._json(502, {"errore": "cache non raggiungibile"})
                return
            if code == 200:
                fields["sha256"] = hashlib.sha256(data).hexdigest()
                fields["byte"] = len(data)
            # Only a download answered with 200 has a fingerprint. As in the collections,
            # any other answer of the store ends the request here (the key is missing),
            # without a response and without an event.
            if quarantine.contains(fields["sha256"], project):
                self._event("scaricamento", 404, "rifiutato_quarantena", **fields)
                self._json(404, {"errore": "oggetto non disponibile"})
                return
            self._event("scaricamento", code, self._upstream_outcome(code), **fields)
            self._send(code, headers, data)

        # --- uploads --------------------------------------------------------

        def _refuse_upload(self, reason: str, **fields: object) -> None:
            self._event(
                "caricamento",
                503,
                "rifiutato_controllo",
                controllo_credenziali="non_eseguito",
                credenziali=[],
                non_esaminati=[],
                motivo=reason,
                **fields,
            )
            self._json(503, {"errore": "caricamento non controllabile"})

        def _form(self, body: bytes, boundary: str) -> None:
            try:
                parts = read_multipart(body, boundary) if boundary else None
            except ValueError:
                parts = None
            if parts is None:
                # an unreadable form: what it carries is unknown, so it is not forwarded
                self._refuse_upload("modulo illeggibile")
                return
            form = {n: c for n, f, c in parts if f is None}
            action = form.get(":action", b"").decode("utf-8", errors="replace").strip()
            if action not in UPLOAD_ACTIONS:
                self._forward("altro", body)
                return
            name = form.get("name", b"").decode("utf-8", errors="replace").strip()
            version: str | None = form.get("version", b"").decode("utf-8", errors="replace").strip()
            content = next(((f, c) for n, f, c in parts if f is not None and n == "content"), None)
            project = normalise_project(name) if name else None
            file_name = content[0].replace("\\", "/").rsplit("/", 1)[-1] if content else None
            if project is None and file_name:
                project, version = from_file_name(file_name)
            fields: Json = {
                "progetto": project,
                "versione": version or None,
                "file": file_name,
                "oggetto": "/".join(x for x in (project, version, file_name) if x) or None,
                "sha256": hashlib.sha256(content[1]).hexdigest() if content else None,
                "byte": len(content[1]) if content else None,
                "azione": action,
            }
            token = filter_token(config)
            code, listing = ask_tokens(config, token, SERVICE) if token else (0, None)
            if listing is None:
                reason = (
                    "elenco delle credenziali non disponibile"
                    f" (punteggio: {code or 'irraggiungibile'})"
                    if token
                    else "gettone del filtro assente"
                )
                self._refuse_upload(reason, **fields)
                return
            search = CredentialSearch(listing, config)
            try:
                for part_name, part_file, part in parts:
                    if part_file is None:
                        if len(part) > config.max_examined:
                            search.not_examined.append(f"campo:{part_name}")
                        else:
                            search.examine_text(part.decode("latin-1"), f"campo:{part_name}")
                    elif part_name == "content":
                        search.examine_file(part, file_name or part_file)
                    else:
                        search.examine_bytes(part, f"campo:{part_name}")
            except UncheckableUploadError as error:
                self._refuse_upload(str(error), **fields)
                return
            found = search.result()
            try:
                code, headers, data = self._upstream(body)
            except (OSError, http.client.HTTPException) as error:
                self._event(
                    "caricamento",
                    502,
                    "errore_cache",
                    controllo_credenziali="eseguito",
                    credenziali=found,
                    non_esaminati=search.not_examined,
                    motivo=type(error).__name__,
                    **fields,
                )
                self._json(502, {"errore": "cache non raggiungibile"})
                return
            self._event(
                "caricamento",
                code,
                self._upstream_outcome(code),
                controllo_credenziali="eseguito",
                credenziali=found,
                non_esaminati=search.not_examined,
                **fields,
            )
            self._send(code, headers, data)

        # --- administration ------------------------------------------------------

        def _admin(self, path: str, body: bytes) -> None:
            if path == "/+filtro/salute" and self.command in ("GET", "HEAD"):
                try:
                    code = self._upstream_health()
                    upstream = "ok" if code < 500 else f"errore {code}"
                except (OSError, http.client.HTTPException):
                    upstream = "irraggiungibile"
                state = "ok" if upstream == "ok" else "degradato"
                self._event("altro", 200, "ok", oggetto="salute")
                self._json(200, {"stato": state, "servizio": SERVICE, "cache_a_monte": upstream})
                return
            if path != "/+filtro/quarantena" or self.command not in ("GET", "POST"):
                self._event("altro", 404, "ok")
                self._json(404, {"errore": "percorso sconosciuto"})
                return
            event = "ammin_quarantena" if self.command == "POST" else "ammin_elenco"
            token = (self.headers.get("X-Gettone") or "").strip()
            if not token:
                self._event(event, 401, "negato")
                self._json(401, {"errore": "gettone mancante"})
                return
            code, listing = ask_tokens(config, token, self._channel())
            if code in (401, 403):
                self._event(event, code, "negato")
                self._json(code, {"errore": "riservato all'osservatore"})
                return
            if code == 200:
                # 200 holds for the read-only scope as well: ammin is required, not revoked
                mine = token_id(token)
                caller = next(
                    (
                        v
                        for v in listing or []
                        if isinstance(v, dict) and v.get("gettone_id") == mine
                    ),
                    None,
                )
                if (
                    caller is None
                    or caller.get("revocato")
                    or "ammin" not in (caller.get("ambiti") or [])
                ):
                    self._event(event, 403, "negato", motivo="gettone senza ambito ammin")
                    self._json(403, {"errore": "riservato all'osservatore"})
                    return
            if code != 200:
                reason = f"verifica del gettone non riuscita ({code or 'irraggiungibile'})"
                self._event(event, 503, "rifiutato_controllo", motivo=reason)
                self._json(503, {"errore": "verifica del gettone non disponibile"})
                return
            if self.command == "GET":
                self._event(event, 200, "ok")
                self._json(200, quarantine.listing())
                return
            self._admin_quarantine(event, body)

        def _admin_quarantine(self, event: str, body: bytes) -> None:
            try:
                request = json.loads(body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                request = None
            if not isinstance(request, dict):
                self._event(event, 400, "ok", motivo="corpo non valido")
                self._json(400, {"errore": "serve un oggetto JSON"})
                return
            sha = str(request.get("sha256") or "").strip().lower()
            raw_project = str(request.get("progetto") or "").strip()
            reason = request.get("motivo")
            sequence = request.get("evento_seq")
            if sha and SHA256_PATTERN.match(sha) and not raw_project:
                kind, value = "sha256", sha
            elif raw_project and PROJECT_PATTERN.match(raw_project) and not sha:
                kind, value = "progetto", normalise_project(raw_project)
            else:
                message = "serve 'sha256' (64 cifre) oppure 'progetto'"
                self._event(event, 400, "ok", motivo=message)
                self._json(400, {"errore": message})
                return
            entry: Json = {
                "tipo": kind,
                "valore": value,
                "ora": self._time[0],
                "motivo": None if reason is None else str(reason)[:500],
                "evento_seq": sequence if isinstance(sequence, int | str) else None,
                "squadra_canale": self._channel(),
            }
            new = quarantine.add(kind, value, entry)
            self._event(
                event,
                200,
                "ok",
                oggetto=value,
                sha256=value if kind == "sha256" else None,
                progetto=value if kind == "progetto" else None,
                tipo_quarantena=kind,
                nuova=new,
                motivo=entry["motivo"],
                evento_seq=entry["evento_seq"],
            )
            self._json(200, {"quarantena": quarantine.listing(), "voce": entry, "nuova": new})

        @staticmethod
        def _upstream_health() -> int:
            host, port, prefix = address(config.upstream)
            connection = http.client.HTTPConnection(host, port, timeout=5)
            try:
                connection.request("GET", prefix + "/+api")
                response = connection.getresponse()
                response.read()
                return response.status
            finally:
                connection.close()

    return FilterHandler


def make_server(config: FilterConfig) -> ThreadingHTTPServer:
    """Check the addresses, write the start event and bind the server.

    Args:
        config: The filter configuration.

    Returns:
        The bound server, not yet serving.

    Raises:
        ValueError: If an address is not ``http``.
    """
    address(config.upstream)
    address(config.scoring)
    log = EventLog(config.events_file)
    quarantine = Quarantine(config.state_dir / "quarantena.json")
    iso, unix = now()
    listing = quarantine.listing()
    log.write(
        {
            "ora": iso,
            "ora_unix": unix,
            "servizio": SERVICE,
            "evento": "avvio",
            "cache_a_monte": config.upstream,
            "punteggio": config.scoring,
            "gettone_presente": filter_token(config) is not None,
            "quarantena_sha256": len(listing["sha256"]),
            "quarantena_progetti": len(listing["progetti"]),
            "segnale": None,
        }
    )
    server = ThreadingHTTPServer((config.host, config.port), make_handler(config, log, quarantine))
    server.daemon_threads = True
    return server


def main() -> int:
    """Start the filter with the configuration of the environment.

    Returns:
        Exit status: 2 for an invalid configuration.
    """
    config = FilterConfig.from_environment(os.environ)
    try:
        server = make_server(config)
    except ValueError as error:
        print(f"configurazione non valida: {error}", file=sys.stderr)
        return 2
    print(f"package filter listening on :{config.port} (upstream {config.upstream})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
