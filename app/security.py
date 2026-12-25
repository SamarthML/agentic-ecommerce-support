"""Who is asking: the signed customer cookie and the admin token."""

import hashlib
import secrets

from itsdangerous import BadData, URLSafeTimedSerializer

COOKIE_NAME: str = "support_session"
SESSION_SECONDS: int = 8 * 60 * 60


class SessionSigner:
    """Turns a customer ID into a signed cookie value and back.

    The cookie can be read by its owner, but not changed: any change breaks the
    signature, which can only be made with SESSION_SECRET.
    """

    def __init__(self, secret: str) -> None:
        self._serializer = URLSafeTimedSerializer(
            secret, salt="customer-session", signer_kwargs={"digest_method": hashlib.sha256}
        )

    def sign(self, customer_id: int) -> str:
        return self._serializer.dumps(customer_id)

    def read(self, cookie: str) -> int | None:
        """The customer ID, or None if the cookie is missing, changed or too old."""
        try:
            value = self._serializer.loads(cookie, max_age=SESSION_SECONDS)
        except BadData:
            return None
        return value if type(value) is int else None


def is_admin(authorization: str, admin_token: str) -> bool:
    """Check an "Authorization: Bearer <token>" header.

    compare_digest takes the same time wherever the first wrong character is, so the
    response time does not help anyone guess the token.
    """
    scheme, _, token = authorization.partition(" ")
    same = secrets.compare_digest(token.encode("utf-8"), admin_token.encode("utf-8"))
    return scheme.lower() == "bearer" and same
