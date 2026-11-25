import contextlib
import email.message
import io
import ipaddress
import logging
import os
import socket
import sys
import urllib.parse
from collections.abc import AsyncIterator
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.applications import Starlette
from markitdown import (
    FileConversionException,
    MarkItDown,
    StreamInfo,
    UnsupportedFormatException,
)
import requests
import requests.adapters
import urllib3
import urllib3.connection
import uvicorn

logger = logging.getLogger(__name__)

# Initialize the MCP server for MarkItDown
mcp = MCPServer("markitdown")


@mcp.tool()
async def convert_to_markdown(uri: str) -> str:
    """Convert a document to markdown.

    `uri` is a data: URI holding the document (for example
    data:application/pdf;base64,...) or an http: or https: URL on the public
    internet. file: URIs and private, loopback or link-local addresses are refused.
    """
    converter = MarkItDown(enable_plugins=check_plugins_enabled())
    try:
        scheme = uri.split(":", 1)[0].lower() if ":" in uri else ""
        if scheme == "data":
            return converter.convert_uri(uri).markdown
        if scheme in ("http", "https"):
            stream, stream_info = fetch_public(uri)
            return converter.convert_stream(stream, stream_info=stream_info).markdown
        raise ValueError(
            f"Unsupported URI scheme: {scheme or uri[:20]}. "
            "Supported schemes are: data:, http:, https:"
        )

    except BlockedAddress as exc:
        raise ToolError(
            "Refusing to fetch the resource: it is not on a public address."
        ) from exc
    except ResourceTooLarge as exc:
        raise ToolError(
            f"The resource is larger than the {max_fetch_bytes() // 2**20} MB limit."
        ) from exc
    # SDK 2.x only exposes ToolError messages.
    except UnsupportedFormatException as exc:
        raise ToolError(str(exc)) from exc
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        raise ToolError(
            f"Fetching the resource failed with HTTP status {status}."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ToolError("Could not fetch the resource.") from exc
    except FileConversionException as exc:
        raise ToolError("File conversion failed.") from exc
    except OSError as exc:
        # str(exc) embeds the resolved path; errno's fixed strerror does not.
        detail = (
            os.strerror(exc.errno) if exc.errno else "the resource could not be read"
        )
        raise ToolError(f"Could not read the resource: {detail}.") from exc
    except ValueError as exc:
        # URI validation failures, which only restate the URI the client supplied.
        raise ToolError(str(exc)) from exc


# --- Fetching public URLs only -------------------------------------------------
#
# The server may run where its user can reach things the client should not: local
# files, loopback services, the LAN, cloud metadata endpoints. Every connection,
# including each redirect hop, checks the address the socket actually connected to,
# so DNS tricks (rebinding, a public name resolving to 127.0.0.1) cannot get past it.


class BlockedAddress(Exception):
    """A connection reached a non-public address. Deliberately not an OSError, so
    urllib3 and requests let it propagate instead of retrying or wrapping it."""


class ResourceTooLarge(Exception):
    pass


def is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


class _PublicOnlyConnectionMixin:
    def _new_conn(self):  # type: ignore[no-untyped-def]
        # Refuse before connecting, so connection errors can't be used to probe
        # which private hosts and ports exist...
        host = getattr(self, "_dns_host", self.host).strip("[]")  # type: ignore[attr-defined]
        try:
            infos = socket.getaddrinfo(host, self.port, type=socket.SOCK_STREAM)  # type: ignore[attr-defined]
        except socket.gaierror:
            infos = []  # let urllib3 report the resolution failure
        if any(not is_public_address(info[4][0]) for info in infos):
            raise BlockedAddress()
        # ...and check the peer after, in case the name resolved differently then.
        sock = super()._new_conn()  # type: ignore[misc]
        if not is_public_address(sock.getpeername()[0]):
            sock.close()
            raise BlockedAddress()
        return sock


class _PublicHTTPConnection(_PublicOnlyConnectionMixin, urllib3.connection.HTTPConnection):
    pass


class _PublicHTTPSConnection(
    _PublicOnlyConnectionMixin, urllib3.connection.HTTPSConnection
):
    pass


class _PublicHTTPPool(urllib3.HTTPConnectionPool):
    ConnectionCls = _PublicHTTPConnection


class _PublicHTTPSPool(urllib3.HTTPSConnectionPool):
    ConnectionCls = _PublicHTTPSConnection


class _PublicOnlyAdapter(requests.adapters.HTTPAdapter):
    def init_poolmanager(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        super().init_poolmanager(*args, **kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            "http": _PublicHTTPPool,
            "https": _PublicHTTPSPool,
        }


def max_fetch_bytes() -> int:
    return int(os.getenv("MARKITDOWN_MAX_FETCH_BYTES", str(20 * 2**20)))


def fetch_public(url: str) -> tuple[io.BytesIO, StreamInfo]:
    """Downloads a public URL, at most max_fetch_bytes(), and describes it."""
    limit = max_fetch_bytes()
    with requests.Session() as session:
        session.trust_env = False  # no proxies or .netrc from the environment
        session.max_redirects = 5
        session.headers["User-Agent"] = "markitdown-mcp"
        session.mount("http://", _PublicOnlyAdapter(max_retries=0))
        session.mount("https://", _PublicOnlyAdapter(max_retries=0))
        with session.get(url, stream=True, timeout=(10, 30)) as response:
            response.raise_for_status()
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > limit:
                raise ResourceTooLarge()
            buffer = io.BytesIO()
            for chunk in response.iter_content(chunk_size=65536):
                buffer.write(chunk)
                if buffer.tell() > limit:
                    raise ResourceTooLarge()
            buffer.seek(0)
            return buffer, describe_response(response)


def describe_response(response: requests.Response) -> StreamInfo:
    header = email.message.Message()
    for name in ("content-type", "content-disposition"):
        if name in response.headers:
            header[name] = response.headers[name]
    mimetype = header.get_content_type() if "content-type" in header else None
    filename = header.get_filename() or None
    if filename is None:
        path = urllib.parse.urlparse(response.url).path
        if os.path.splitext(path)[1]:
            filename = os.path.basename(path)
    extension = os.path.splitext(filename)[1] or None if filename else None
    return StreamInfo(
        mimetype=mimetype,
        charset=header.get_content_charset(),
        filename=filename,
        extension=extension,
        url=response.url,
    )


def check_plugins_enabled() -> bool:
    return os.getenv("MARKITDOWN_ENABLE_PLUGINS", "false").strip().lower() in (
        "true",
        "1",
        "yes",
    )


def create_starlette_app(
    mcp_server: MCPServer, *, host: str = "127.0.0.1", debug: bool = False
) -> Starlette:
    sse_app = mcp_server.sse_app(host=host)
    http_app = mcp_server.streamable_http_app(
        json_response=True,
        stateless_http=True,
        host=host,
    )

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Run both sub-apps' lifespans (the Streamable HTTP session manager)."""
        async with sse_app.router.lifespan_context(app):
            async with http_app.router.lifespan_context(app):
                yield

    return Starlette(
        debug=debug,
        routes=[*sse_app.routes, *http_app.routes],
        lifespan=lifespan,
    )


# Main entry point
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run a MarkItDown MCP server")

    parser.add_argument(
        "--http",
        action="store_true",
        help="Run the server with Streamable HTTP and SSE transport rather than STDIO (default: False)",
    )
    parser.add_argument(
        "--sse",
        action="store_true",
        help="(Deprecated) An alias for --http (default: False)",
    )
    parser.add_argument(
        "--host", default=None, help="Host to bind to (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=None, help="Port to listen on (default: 3001)"
    )
    args = parser.parse_args()

    use_http = args.http or args.sse

    if not use_http and (args.host or args.port):
        parser.error(
            "Host and port arguments are only valid when using streamable HTTP or SSE transport (see: --http)."
        )
        sys.exit(1)

    if use_http:
        host = args.host if args.host else "127.0.0.1"
        if args.host and args.host not in ("127.0.0.1", "localhost"):
            print(
                "\n"
                "WARNING: The server is being bound to a non-localhost interface "
                f"({host}).\n"
                "This exposes the server to other machines on the network or Internet.\n"
                "The server has NO authentication and runs with your user's privileges.\n"
                "Any process or user that can reach this interface can convert documents\n"
                "and make it fetch public URLs.\n"
                "Only proceed if you understand the security implications.\n",
                file=sys.stderr,
            )
        starlette_app = create_starlette_app(mcp, host=host, debug=True)
        uvicorn.run(
            starlette_app,
            host=host,
            port=args.port if args.port else 3001,
        )
    else:
        mcp.run()


if __name__ == "__main__":
    main()
