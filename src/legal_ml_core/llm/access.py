"""Who may call which LLM, and with which credential."""

import ipaddress
import socket
from dataclasses import dataclass, field
from typing import Optional
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken
from flask import current_app

from ..db import db
from ..models import LLMAcknowledgement, LLMCredential, LLMUsage
from .client import OpenAICompatibleClient
from .config import setting, shared_endpoint
# free_without_paid_fallback lives with is_free_model; it is re-exported here
# for the callers that import it from access.
from .models_list import free_without_paid_fallback, is_free_model  # noqa: F401

SHARED_KEY_FEATURE = "llm.shared_key"


class CredentialError(Exception):
    """A stored key can't be used, with a message that is safe to show."""


@dataclass
class Credential:
    mode: str  # "shared" | "byok"
    base_url: str
    api_key: Optional[str]
    model: str
    destination: str
    extra_body: dict = field(default_factory=dict)

    @property
    def host(self):
        """The endpoint the key sends to (``url_host``), or ``""`` when it
        names no host."""
        return url_host(self.base_url)

    def client(self):
        return OpenAICompatibleClient(
            self.base_url, self.api_key, self.model, self.extra_body
        )


def _fernet():
    key = setting("LLM_ENCRYPTION_KEY")
    if not key:
        raise CredentialError("Storing API keys is not configured on this platform.")
    return Fernet(key)


def encrypt_key(api_key):
    return _fernet().encrypt(api_key.encode()).decode()


def decrypt_key(encrypted):
    try:
        return _fernet().decrypt(encrypted.encode()).decode()
    except InvalidToken:
        raise CredentialError("The stored API key can't be read. Please add it again.")


def _is_public(host):
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    addresses = {info[4][0] for info in infos}
    return bool(addresses) and all(
        ipaddress.ip_address(a).is_global for a in addresses
    )


def validate_byok_url(base_url):
    """Stop a user-supplied URL from reaching internal services.

    Returns the hostname, or raises ``CredentialError``. It runs when the key is
    saved and again before each use, since DNS can change in between.
    """
    parsed = urlparse(base_url or "")
    host = parsed.hostname
    if parsed.scheme != "https" or not host or parsed.username or parsed.password:
        raise CredentialError("The base URL must be a plain https URL.")
    if not usable_host(base_url):
        raise CredentialError("The base URL's host and port are too long.")

    allowed = setting("LLM_BYOK_ALLOWED_HOSTS")
    if allowed:
        if isinstance(allowed, str):
            allowed = [h.strip() for h in allowed.split(",")]
        if host not in allowed:
            raise CredentialError("This base URL is not allowed on this platform.")
    elif not _is_public(host):
        raise CredentialError("The base URL must point to a public host.")
    return host


def shared_key_allowed(claims):
    """Fails closed: needs a verified email and a host gate that says yes."""
    if not claims or claims.get("email_verified") is not True:
        return False
    gate = current_app.config.get("FEATURE_GATE")
    if gate is None:
        return False
    try:
        return bool(gate(SHARED_KEY_FEATURE, claims))
    except Exception:
        current_app.logger.exception("FEATURE_GATE failed; denying the shared key")
        return False


_DEFAULT_PORTS = {"https": 443, "http": 80}


def url_host(base_url):
    """The endpoint a URL sends to, as consent is kept for it (BAIGLE #233).

    The lower-cased host, an IPv6 address in brackets, with ``:port`` only when
    the URL names a port that isn't its scheme's default, and an ``http://``
    prefix (the scheme's own) when the scheme isn't https. So ``https://api.openai.com/v1`` is
    ``api.openai.com``, as own-key acknowledgements have always been saved.
    ``""`` when the URL names no host, can't be parsed, or has a bad port.
    """
    try:
        parsed = urlparse(base_url or "")
        host = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        return ""
    if not host:
        return ""
    if ":" in host:
        host = f"[{host}]"
    scheme = parsed.scheme.lower()
    if port is not None and port != _DEFAULT_PORTS.get(scheme):
        host = f"{host}:{port}"
    return host if scheme == "https" else f"{scheme or 'http'}://{host}"


# LLMAcknowledgement.destination's length.
_DESTINATION_MAX = 255


def usable_host(base_url):
    """``url_host``, or ``""`` when it names no host or wouldn't fit the
    destination it is consented to as."""
    host = url_host(base_url)
    return host if len(host) <= _DESTINATION_MAX else ""


def shared_destination(label, base_url):
    """What a project consents to for the shared key: the operator's label and
    the host it sends to, so moving the endpoint to another host or port under
    the same label asks again (BAIGLE #262). Just the host when the label is
    empty, already names it, or wouldn't fit beside it."""
    host = url_host(base_url)
    label = (label or "").strip()
    if not label or label.lower() == host:
        return host
    named = f"{label} ({host})"
    return host if len(named) > _DESTINATION_MAX else named


def _shared_credential():
    endpoint = shared_endpoint()
    if endpoint is None:
        return None
    return Credential(
        mode="shared",
        base_url=endpoint["base_url"],
        api_key=endpoint.get("api_key"),
        model=endpoint["model"],
        destination=shared_destination(endpoint.get("destination"), endpoint["base_url"]),
        extra_body=endpoint.get("extra_body") or {},
    )


def _byok_credential(owner_id):
    row = LLMCredential.query.filter_by(owner_id=owner_id).first()
    if row is None:
        return None
    return Credential(
        mode="byok",
        base_url=row.base_url,
        api_key=decrypt_key(row.encrypted_key),
        model=row.model,
        destination=url_host(row.base_url),
    )


def _checked(credential):
    if credential is not None and credential.mode == "byok":
        validate_byok_url(credential.base_url)
    return credential


def resolve_credential(owner_id, claims):
    """The credential for a request. A user's own key wins over the shared key."""
    byok = _byok_credential(owner_id)
    if byok is not None:
        return _checked(byok)
    return _shared_credential() if shared_key_allowed(claims) else None


def free_model_for(owner_id, claims):
    """Whether the model ``resolve_credential`` would pick is a free one.

    Reads the saved key's base URL and model, or the shared endpoint's, without
    decrypting anything. The host's rate limiter calls this, so it never raises:
    any failure answers False.
    """
    try:
        row = LLMCredential.query.filter_by(owner_id=owner_id).first()
        if row is not None:
            return is_free_model(row.base_url, row.model)
        if not shared_key_allowed(claims):
            return False
        endpoint = shared_endpoint()
        if endpoint is None:
            return False
        return free_without_paid_fallback(
            endpoint["base_url"], endpoint["model"], endpoint.get("extra_body")
        )
    except Exception:
        try:
            db.session.rollback()
        except Exception:
            pass
        try:
            current_app.logger.exception("free_model_for failed; treating the model as paid")
        except Exception:
            pass
        return False


def credential_for_mode(owner_id, mode):
    """The worker's lookup. The API decided the mode when it queued the job."""
    if mode == "shared":
        return _shared_credential()
    return _checked(_byok_credential(owner_id))


def acknowledgement_scope(dataset):
    """What an acknowledgement covers: the dataset's project, else the dataset."""
    return str(dataset.project_id or dataset.id)


def acknowledgement(owner_id, scope_id, destination):
    return LLMAcknowledgement.query.filter_by(
        owner_id=owner_id, scope_id=scope_id, destination=destination
    ).first()


def purge_owner_llm_data(owner_id):
    """Remove what the LLM feature holds for an owner, for account erasure.

    Hosts call this from their own account deletion. Prompts and suggestions go
    with the owner's datasets.
    """
    for model in (LLMCredential, LLMAcknowledgement, LLMUsage):
        model.query.filter_by(owner_id=owner_id).delete()
    db.session.commit()
