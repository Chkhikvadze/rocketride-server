# =============================================================================
# MIT License
# Copyright (c) 2024 RocketRide Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# =============================================================================

"""
The engine's side of the egress service: where an engine reaches it, and with what token.

Everything here runs inside an engine:

- :class:`ProxyEndpoints`: where this engine reaches the service's listeners
  and the engine's per-launch token, read from the ``egress`` section of the
  task file (written by the server at launch).
- :func:`set_binding_source`, :func:`current_binding`, :func:`sent_binding`:
  the binding (the request's ``correlationId``) of the work current where a
  call is made.
- :func:`shared_ssl_context`: one TLS context per process. A client that builds
  its own loads the CA bundle every time (measured: 808 KB and 5.4 ms per httpx
  client, against 21 KB and 0.16 ms with a shared context).
- :class:`NodeGateway`: the endpoints, bound. The engine's data server builds
  it from the task file and installs it with ``rocketlib.setNodeGateway``.
"""

from __future__ import annotations

import ssl
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional


#: The engine runtimes (plan §1.5); the token is the password only under spawn.
RUNTIMES = ('spawn', 'docker', 'k8s')

#: The listeners an engine may reach (plan §2).
LISTENERS = (
    'http',
    'doors',
    'connect',
    'grpc',
    'postgres',
    'mysql',
    'mariadb',
    'redis',
    'bolt',
    'mongo',
    'clickhouse',
    'iggy',
)


class EgressConfigError(ValueError):
    """The task file's ``egress`` section, or a credential's resolved value, is not usable."""


# ==== The binding ================================================================
#
# The binding of the work current where a call is made: the server-minted
# correlationId of the request current there, as the engine's billing sees it
# (the request tree the work is charged to). Work that belongs to no request
# (a node global being built, a listener's own loop, a scan) names the
# explicit none, NO_BINDING.

#: The binding part that names no request: engine-level work (the C++ twin is ``egress::NoBinding``).
NO_BINDING = '-'


def _no_binding() -> str:
    """The binding source with none installed: no request is ever current."""
    return ''


_binding_source: Callable[[], str] = _no_binding


def set_binding_source(source: Optional[Callable[[], str]]) -> None:
    """
    Install what names the binding of the work current on the calling thread or task.

    The engine's data server installs it (the binding of the request tree current there).

    Args:
        source: Returns the current binding's ``correlationId``, or ``''``; None removes it.
    """
    global _binding_source
    _binding_source = source if source is not None else _no_binding


def current_binding() -> str:
    """
    The binding of the work current on the calling thread or task: its ``correlationId``, or ``''`` for none.

    Returns:
        The binding; ``''`` when no request is current, no source is
        installed, or the source failed.
    """
    try:
        binding = _binding_source()
    except Exception:  # noqa: BLE001 - never fails a call over it: no binding is the strictest answer
        return ''
    return binding if isinstance(binding, str) else ''


def sent_binding() -> str:
    """
    The binding part a call names now: the current binding, or :data:`NO_BINDING`.

    Returns:
        The current binding's ``correlationId``, else ``-``.
    """
    return current_binding() or NO_BINDING


@dataclass(frozen=True)
class ProxyEndpoints:
    """
    Where this engine reaches its proxy, and the proof it presents.

    Attributes:
        runtime: ``spawn``, ``docker`` or ``k8s``.
        host: The proxy's address as this engine reaches it.
        ports: The port of each listener this engine may use.
        token: The engine's per-launch token.
        ca: The CA bundle's path under k8s, where the hop is TLS; None elsewhere.
    """

    runtime: str
    host: str
    ports: Mapping[str, int]
    token: str = field(repr=False)
    ca: Optional[str] = None

    @classmethod
    def from_task_file(cls, section: Mapping[str, Any]) -> 'ProxyEndpoints':
        """
        Read the task file's ``egress`` section.

        Args:
            section: ``{runtime, host, ports: {name: port}, token, ca?}``.

        Returns:
            The endpoints.

        Raises:
            EgressConfigError: A field is missing or not usable.
        """
        # Step 1: the fields every runtime has
        try:
            runtime, host, token = section['runtime'], section['host'], section['token']
            ports = dict(section['ports'])
        except (KeyError, TypeError, ValueError) as error:
            raise EgressConfigError(f"The task file's egress section lacks {error}") from None
        if runtime not in RUNTIMES:
            raise EgressConfigError(f'Unknown runtime {runtime!r}')
        if not host or not isinstance(token, str) or not token:
            raise EgressConfigError('The egress section names no proxy host or token')

        # Step 2: every port is a known listener on a real port
        for name, port in ports.items():
            if name not in LISTENERS or not isinstance(port, int) or not 0 < port < 65536:
                raise EgressConfigError(f'Listener {name!r} has no usable port')

        # Step 3: TLS on the hop exactly under k8s
        ca = section.get('ca')
        if (runtime == 'k8s') != bool(ca):
            raise EgressConfigError('A CA bundle is given under k8s, and only there')
        return cls(runtime, host, ports, token, ca)

    @property
    def scheme(self) -> str:
        """``https`` when the hop is TLS (k8s), else ``http``."""
        return 'https' if self.ca else 'http'

    def address(self, listener: str) -> str:
        """
        ``host:port`` of one listener, the host bracketed when it is IPv6.

        Args:
            listener: The listener's name.

        Returns:
            The address.

        Raises:
            EgressConfigError: This engine has no such listener.
        """
        if listener not in self.ports:
            raise EgressConfigError(f'This engine reaches no {listener!r} listener')
        host = f'[{self.host}]' if ':' in self.host else self.host
        return f'{host}:{self.ports[listener]}'


#: The one ALPN list the shared context offers.
SHARED_ALPN = ('http/1.1',)


class _PinnedAlpnContext(ssl.SSLContext):
    """
    A TLS context whose ALPN list is fixed when it is built: a client's later change to it is ignored.

    httpcore sets the ALPN list on the context it is given at every TLS
    connect (``['http/1.1', 'h2']`` for an HTTP/2 client, ``['http/1.1']``
    otherwise). On a context every client shares, an HTTP/2 client's list
    could be the one an HTTP/1.1-only client's handshake offers, and a
    server that picks h2 then gets HTTP/1.1 on an h2 connection. Pinned to
    HTTP/1.1, every client negotiates HTTP/1.1, which every client speaks
    (httpcore uses h2 only when the handshake selected it).
    """

    def set_alpn_protocols(self, alpn_protocols: Iterable[str]) -> None:
        """Ignored: the list stays the one the context was built with."""
        return None


#: The settings ``ssl.create_default_context()`` may give a client context, in
#: the order they are copied (verify_mode before check_hostname, which needs it).
#: Python 3.13 adds VERIFY_X509_PARTIAL_CHAIN and VERIFY_X509_STRICT to
#: verify_flags; copying the factory's values keeps whatever a version sets.
_FACTORY_SETTINGS = (
    'verify_mode',
    'check_hostname',
    'verify_flags',
    'options',
    'minimum_version',
    'maximum_version',
    'post_handshake_auth',
    'hostname_checks_common_name',
    'keylog_filename',
)


def _new_shared_context() -> ssl.SSLContext:
    """
    A context exactly as ``ssl.create_default_context()`` builds one for a client, with its ALPN list pinned.

    The factory's own context is built and each of its settings copied, so the
    shared context never verifies less strictly than the default does on the
    Python running it, whatever that version's factory sets.

    Returns:
        The context: the factory's settings, the system's default CA
        certificates loaded as the factory loads them, ALPN ``http/1.1``.
    """
    factory = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)
    context = _PinnedAlpnContext(ssl.PROTOCOL_TLS_CLIENT)
    for name in _FACTORY_SETTINGS:
        if hasattr(factory, name):
            setattr(context, name, getattr(factory, name))
    context.load_default_certs(ssl.Purpose.SERVER_AUTH)
    ssl.SSLContext.set_alpn_protocols(context, list(SHARED_ALPN))
    return context


_ssl_lock = threading.Lock()
_ssl_contexts: Dict[Optional[str], ssl.SSLContext] = {}


def shared_ssl_context(ca: Optional[str] = None) -> ssl.SSLContext:
    """
    The process's one TLS context (per extra CA bundle), built once.

    Its ALPN list is pinned to HTTP/1.1 (:class:`_PinnedAlpnContext`), so the
    clients that share it never change what one another's handshakes offer.

    Args:
        ca: An extra CA bundle to trust (our CA under k8s), or None.

    Returns:
        The context, shared by every client that asks.
    """
    with _ssl_lock:
        context = _ssl_contexts.get(ca)
        if context is None:
            context = _new_shared_context()
            if ca:
                context.load_verify_locations(cafile=ca)
            _ssl_contexts[ca] = context
        return context


class NodeGateway:
    """
    This engine's endpoints, as the data server installs them with ``rocketlib.setNodeGateway``.

    Built once per engine process from the task file's ``egress`` section.
    The engine's token stays inside this object.
    """

    __slots__ = ('_endpoints',)

    def __init__(self, endpoints: ProxyEndpoints) -> None:
        """
        Args:
            endpoints: This engine's proxy, from the task file.
        """
        self._endpoints = endpoints

    @classmethod
    def from_task(cls, task: Mapping[str, Any]) -> Optional['NodeGateway']:
        """
        The gateway a task file names.

        Args:
            task: The whole task file.

        Returns:
            The gateway, or None when the task file has no ``egress`` section
            (the proxy is off, or this runtime is not wired to it yet).

        Raises:
            EgressConfigError: The section is there and not usable.
        """
        # Step 1: no section, no proxy
        section = task.get('egress')
        if section is None:
            return None

        # Step 2: the section, checked field by field
        if not isinstance(section, Mapping):
            raise EgressConfigError("The task file's egress section is not an object")
        return cls(ProxyEndpoints.from_task_file(section))

    def __repr__(self) -> str:
        """The runtime only: the endpoints carry the token."""
        return f'NodeGateway(runtime={self._endpoints.runtime!r})'
