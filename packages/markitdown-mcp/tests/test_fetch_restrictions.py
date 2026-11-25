"""http(s) fetches reach only public addresses, follow redirects only to public
addresses, and stop at the size limit.

Local test servers run on loopback, which is never public, so tests that need a
"public" server mark one loopback address as allowed and leave the rest blocked.
"""

import asyncio
import http.server
import socket
import threading

import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from markitdown_mcp import __main__ as server


def call_convert(uri: str):
    return asyncio.run(server.mcp.call_tool("convert_to_markdown", {"uri": uri}))


class Handler(http.server.BaseHTTPRequestHandler):
    redirect_to = None
    body = b"<html><body><h1>Hello</h1><p>public page</p></body></html>"

    def do_GET(self):  # noqa: N802
        if self.path == "/redirect" and self.redirect_to:
            self.send_response(302)
            self.send_header("Location", self.redirect_to)
            self.end_headers()
            return
        if self.path == "/big":
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()  # no Content-Length: the streamed cap must apply
            for _ in range(64):
                self.wfile.write(b"x" * 65536)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


class IPv6Server(http.server.ThreadingHTTPServer):
    address_family = socket.AF_INET6


@pytest.fixture
def local_server():
    servers = []

    def start(host="127.0.0.1"):
        cls = IPv6Server if ":" in host else http.server.ThreadingHTTPServer
        httpd = cls((host, 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://{host}:{httpd.server_address[1]}"

    yield start
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()
    Handler.redirect_to = None


@pytest.fixture
def allow_only(monkeypatch):
    """Treat the given addresses as public and everything else as before."""

    def allow(*addresses):
        real = server.is_public_address
        monkeypatch.setattr(
            server, "is_public_address", lambda a: a in addresses or real(a)
        )

    return allow


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "fe80::1%eth0",
        "fd00::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
    ],
)
def test_non_public_addresses_are_blocked(address):
    assert not server.is_public_address(address)


@pytest.mark.parametrize("address", ["1.1.1.1", "93.184.215.14", "2606:4700::1111"])
def test_public_addresses_are_allowed(address):
    assert server.is_public_address(address)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_loopback_is_refused(local_server, host):
    base = local_server("::1" if host == "[::1]" else "127.0.0.1")
    port = base.rsplit(":", 1)[1]

    with pytest.raises(ToolError) as raised:
        call_convert(f"http://{host}:{port}/")

    assert not isinstance(raised.value, UnexpectedToolError)
    assert "not on a public address" in str(raised.value)


def test_allowed_address_is_fetched_and_converted(local_server, allow_only):
    base = local_server()
    allow_only("127.0.0.1")

    result = call_convert(f"{base}/page.html")

    assert "# Hello" in str(result)
    assert "public page" in str(result)


def test_redirect_to_a_non_public_address_is_refused(local_server, allow_only):
    public = local_server("127.0.0.1")
    private = local_server("127.0.0.2")
    allow_only("127.0.0.1")
    Handler.redirect_to = f"{private}/secret"

    with pytest.raises(ToolError) as raised:
        call_convert(f"{public}/redirect")

    assert "not on a public address" in str(raised.value)


def test_redirect_to_file_is_refused(local_server, allow_only):
    base = local_server()
    allow_only("127.0.0.1")
    Handler.redirect_to = "file:///etc/passwd"

    with pytest.raises(ToolError) as raised:
        call_convert(f"{base}/redirect")

    assert "root:" not in str(raised.value)
    assert "Could not fetch the resource" in str(raised.value)


def test_download_stops_at_the_size_limit(local_server, allow_only, monkeypatch):
    base = local_server()
    allow_only("127.0.0.1")
    monkeypatch.setenv("MARKITDOWN_MAX_FETCH_BYTES", str(2**20))

    with pytest.raises(ToolError) as raised:
        call_convert(f"{base}/big")

    assert "larger than the 1 MB limit" in str(raised.value)


def test_environment_proxies_are_ignored(local_server, allow_only, monkeypatch):
    base = local_server()
    allow_only("127.0.0.1")
    monkeypatch.setenv("HTTP_PROXY", "http://10.0.0.5:3128")
    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.5:3128")

    assert "# Hello" in str(call_convert(f"{base}/page.html"))


def test_private_hosts_are_refused_before_connecting(monkeypatch):
    """Open and closed private ports give the same answer, so the error can't be
    used to scan the server's network."""

    def no_connect(*args, **kwargs):
        raise AssertionError("connected to a private address")

    monkeypatch.setattr(socket, "create_connection", no_connect)
    import urllib3.util.connection

    monkeypatch.setattr(urllib3.util.connection, "create_connection", no_connect)
    for uri in ["http://10.255.255.1:22/", "http://169.254.169.254/", "http://[fd00::1]/"]:
        with pytest.raises(ToolError) as raised:
            call_convert(uri)
        assert "not on a public address" in str(raised.value)
