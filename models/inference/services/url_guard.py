"""Guard for URLs that API callers ask the server to open."""
import asyncio
import socket
from ipaddress import ip_address
from urllib.parse import urlsplit


class BlockedURLError(ValueError):
    """The server refuses to open this URL on behalf of a caller."""


async def ensure_public_url(url: str) -> None:
    """Refuse URLs that do not lead to a public web server.
    
    The browser tool runs inside our network: without this check any API caller could
    read localhost, the Docker network or a cloud metadata service through it.
    
    Args:
        url: Absolute URL to check
        
    Raises:
        BlockedURLError: If the scheme is not HTTP(S), the host cannot be resolved, or one
            of its addresses is private, loopback, link-local or otherwise not public
    """
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError as e:
        raise BlockedURLError(f"Invalid URL: {url}") from e
    
    if parts.scheme not in ("http", "https") or not host:
        raise BlockedURLError(f"Only http(s) URLs can be opened: {url}")
    
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(
            host, port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM
        )
    except (socket.gaierror, UnicodeError) as e:
        raise BlockedURLError(f"Host cannot be resolved: {host}") from e
    
    for *_, sockaddr in addresses:
        address = ip_address(str(sockaddr[0]).split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global or address.is_multicast:
            raise BlockedURLError(f"Host is not on the public internet: {host}")
