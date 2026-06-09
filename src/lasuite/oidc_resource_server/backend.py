"""Resource Server Backend."""

import hashlib
import json
import logging
import time
from json import JSONDecodeError

from django.conf import settings
from django.contrib import auth
from django.core.cache import cache
from django.core.exceptions import ImproperlyConfigured, SuspiciousOperation
from joserfc import jwe as jose_jwe
from joserfc import jwt as jose_jwt
from joserfc.errors import InvalidClaimError, InvalidTokenError, MissingClaimError
from joserfc.jwt import Token
from joserfc.registry import HeaderParameter
from requests.exceptions import HTTPError
from rest_framework.exceptions import AuthenticationFailed

from . import utils
from .clients import AuthorizationServerClient, JWTAuthorizationServerClient

logger = logging.getLogger(__name__)

# R4.a — Introspection cache settings (overridable via Django settings).
# Default TTL ceiling: never cache an introspection response longer than 60s,
# regardless of the token's own remaining lifetime. Subtract a 30s safety
# margin from `exp` so a token that's about to expire isn't served stale.
_DEFAULT_INTROSPECTION_CACHE_MAX_TTL = 60
_DEFAULT_INTROSPECTION_CACHE_SAFETY_MARGIN = 30
_INTROSPECTION_CACHE_KEY_PREFIX = "lasuite:intro:"


class ResourceServerBackend:
    """
    Backend of an OAuth 2.0 resource server.

    This backend is designed to authenticate resource owners to our API using the access token
    they received from the authorization server.

    In the context of OAuth 2.0, a resource server is a server that hosts protected resources and
    is capable of accepting and responding to protected resource requests using access tokens.
    The resource server verifies the validity of the access tokens issued by the authorization
    server to ensure secure access to the resources.

    For more information, visit: https://www.oauth.com/oauth2-servers/the-resource-server/
    """

    authorization_server_client_class = AuthorizationServerClient

    # pylint: disable=too-many-instance-attributes
    def __init__(self):
        """Require client_id, client_secret set and authorization_server_client provided."""
        # pylint: disable=invalid-name
        self.UserModel = auth.get_user_model()

        self._client_id = settings.OIDC_RS_CLIENT_ID
        self._client_secret = settings.OIDC_RS_CLIENT_SECRET
        self._encryption_encoding = settings.OIDC_RS_ENCRYPTION_ENCODING
        self._encryption_algorithm = settings.OIDC_RS_ENCRYPTION_ALGO
        self._signing_algorithm = settings.OIDC_RS_SIGNING_ALGO
        self._scopes = settings.OIDC_RS_SCOPES

        self._authorization_server_client = self.authorization_server_client_class()

        if not self._client_id or not self._client_secret:
            raise ImproperlyConfigured(
                f"Could not instantiate {self.__class__.__name__}: some parameters are missing.",
            )

        self._introspection_claims_registry = jose_jwt.JWTClaimsRegistry(
            iss={"essential": False, "value": self._authorization_server_client.url},
            active={"essential": True},
            # scope is optional in RFC, but mandatory here, it may be missing if `active` is False
            scope={"essential": False},  # content validated in _verify_user_info
            # audience is optional in RFC, but mandatory here: "client_id" or "aud"
            # it might be missing if `active` is False
            **{settings.OIDC_RS_AUDIENCE_CLAIM: {"essential": False}},  # content validated in _verify_user_info
        )

        # Declare the token origin audience: to know where the token comes from
        # and store it for further use in the application
        self.token_origin_audience = None

    def get_user_info_with_introspection(self, access_token):
        """
        Get user info from an access token emitted by the authorization server.

        This method will submit the access token to the authorization server for
        introspection, to ensure its validity and obtain the associated metadata.

        It follows the specifications outlined in RFC7662 https://www.rfc-editor.org/info/rfc7662,
        https://datatracker.ietf.org/doc/html/draft-ietf-oauth-jwt-introspection-response-12.

        In our eGovernment applications, the standard RFC 7662 doesn't provide sufficient security.
        Its introspection response is a plain JSON object. Therefore, we use the draft RFC
        that extends RFC 7662 by returning a signed and encrypted JWT for stronger assurance that
        the authorization server issued the token introspection response.

        R4.a — Results of the introspection round-trip are cached in the Django
        `default` cache backend (LocMem in tests, Redis in prod) for a short
        TTL = min(exp - now - safety_margin, max_ttl). The cache key is derived
        from a SHA256 of the access token so the raw token never leaves
        memory in cleartext form via the cache layer.
        """
        self.token_origin_audience = None  # Reset the token origin audience

        user_info = self._get_user_info_cached(access_token)

        raw_audience = user_info[settings.OIDC_RS_AUDIENCE_CLAIM]
        # The audience claim is a scalar (e.g. ``client_id``) or a list (the ``aud``
        # claim). Preserve a list as-is so callers can membership/intersection-test
        # it; keep a scalar as a string for backward compatibility. (str(["a"]) would
        # never match an allow-list — campus fix for OIDC_RS_AUDIENCE_CLAIM=aud.)
        self.token_origin_audience = (
            raw_audience if isinstance(raw_audience, list) else str(raw_audience)
        )

        return user_info

    def _get_user_info_cached(self, access_token):
        """
        Return the verified user_info dict for ``access_token``, hitting the
        Django cache when a fresh entry is present.

        Cache miss → introspect + verify + cache. Cache hit → re-validate the
        cached payload against the local claims registry on every read (cheap,
        offline) so a payload whose token has already expired between two
        calls cannot be reused.
        """
        cache_key = self._introspection_cache_key(access_token)
        cached = cache.get(cache_key)
        if cached is not None:
            # The cache TTL is the dominant freshness gate, but we also
            # re-validate `exp` defensively in case of clock drift / shared
            # cache anomalies.
            if not self._is_payload_still_fresh(cached):
                cache.delete(cache_key)
            else:
                return cached

        jwt = self._introspect(access_token)
        claims = self._verify_claims(jwt)
        user_info = self._verify_user_info(claims)

        ttl = self._compute_introspection_ttl(user_info)
        if ttl > 0:
            cache.set(cache_key, user_info, timeout=ttl)

        return user_info

    @staticmethod
    def _introspection_cache_key(access_token):
        """Derive a cache key from the access token (SHA256, truncated)."""
        digest = hashlib.sha256(access_token.encode("utf-8")).hexdigest()
        # 16 hex chars = 64 bits of entropy — collision-resistant enough for a
        # cache key while keeping the key short.
        return f"{_INTROSPECTION_CACHE_KEY_PREFIX}{digest[:16]}"

    @staticmethod
    def _compute_introspection_ttl(payload):
        """
        Compute the cache TTL (seconds) for an introspection response.

        TTL = min(exp - now - safety_margin, max_ttl), clamped to >= 0.
        Returns 0 if the payload is already too close to expiry to be worth
        caching.
        """
        max_ttl = getattr(
            settings,
            "OIDC_RS_INTROSPECTION_CACHE_MAX_TTL",
            _DEFAULT_INTROSPECTION_CACHE_MAX_TTL,
        )
        margin = getattr(
            settings,
            "OIDC_RS_INTROSPECTION_CACHE_SAFETY_MARGIN",
            _DEFAULT_INTROSPECTION_CACHE_SAFETY_MARGIN,
        )
        exp = payload.get("exp")
        if exp is None:
            # Without an `exp`, fall back to max_ttl (still short).
            return max(0, int(max_ttl))
        try:
            remaining = int(exp) - int(time.time()) - int(margin)
        except (TypeError, ValueError):
            return 0
        return max(0, min(remaining, int(max_ttl)))

    @staticmethod
    def _is_payload_still_fresh(payload):
        """Return True if the cached payload's `exp` claim is still in the future."""
        exp = payload.get("exp")
        if exp is None:
            # No `exp` to validate against → trust the cache TTL alone.
            return True
        try:
            return int(exp) > int(time.time())
        except (TypeError, ValueError):
            return False

    def get_or_create_user(self, access_token, id_token, payload):
        """
        Maintain API compatibility with OIDCAuthentication class from mozilla-django-oidc.

        The current implementation does not support user creation, it will come later if needed,
        or be implemented in project which requires it.
        """
        return self.get_user(access_token, id_token, payload)

    # pylint: disable=unused-argument
    def get_user(self, access_token, id_token, payload):
        """
        Get user from an access token emitted by the authorization server.

        We don't use the access token here, as we already have the 'payload' parameter
        that contains the introspected information.
        """
        sub = payload.get("sub")
        if sub is None:
            message = "User info contained no recognizable user identification"
            logger.debug(message)
            raise SuspiciousOperation(message)

        try:
            user = self.UserModel.objects.get(sub=sub)
        except self.UserModel.DoesNotExist:
            logger.debug("Login failed: No user with %s found", sub)
            return None

        return user

    def _verify_user_info(self, introspection_response):
        """
        Verify the 'introspection_response' to get valid and relevant user info.

        The 'introspection_response' should be still active, and while authenticating
        the resource owner should have requested relevant scope to access her data in
        our resource server.

        Scope should be configured to match between the AS and the RS. The AS will filter
        all the scopes the resource owner requested to expose only the relevant ones to
        our resource server.
        """
        active = introspection_response["active"]

        if not active:
            message = "Introspected user is not active"
            logger.info("Token introspection refused because user is not active")
            raise SuspiciousOperation(message)  # is it suspicious or just PermissionDenied?

        requested_scopes_str = introspection_response.get("scope", None)
        if requested_scopes_str is None:
            message = "Token introspection failed due to missing 'scope' claim."
            logger.warning(message)
            raise SuspiciousOperation(message)

        requested_scopes = requested_scopes_str.split(" ")
        if set(self._scopes).isdisjoint(set(requested_scopes)):
            message = "Introspection response is missing required scopes."
            logger.warning("Token introspection failed, missing required scopes: %s", requested_scopes)
            raise SuspiciousOperation(message)

        audience = introspection_response.get(settings.OIDC_RS_AUDIENCE_CLAIM, None)
        if not audience:
            logger.warning("Token introspection failed, missing %s claim", settings.OIDC_RS_AUDIENCE_CLAIM)
            raise SuspiciousOperation("Introspection response does not provide source audience.")

        return introspection_response

    def _get_introspection(self, access_token):
        """Request introspection of an access token to the authorization server."""
        try:
            introspection_response = self._authorization_server_client.get_introspection(
                self._client_id,
                self._client_secret,
                access_token,
            )
        except HTTPError as err:
            message = "Could not fetch introspection"
            logger.debug("%s. Exception:", message, exc_info=True)
            raise SuspiciousOperation(message) from err

        return introspection_response

    def _introspect(self, access_token) -> Token:
        """
        Introspect an access token to the authorization server.

        Not implemented here:
         - introspection_str might be a JWT, not a JSON
           and therefore should be decoded
         - introspection_str might be a JWS, not a JSON
           and therefore should be verified (using self._decode)
         - introspection_str might be a JWE, not a JSON
           and therefore should be decrypted (using self._decrypt)
        """
        introspection_str = self._get_introspection(access_token)
        try:
            introspection_data = json.loads(introspection_str)
        except JSONDecodeError as exc:
            raise SuspiciousOperation("Invalid JSON for introspection") from exc

        return Token({}, introspection_data)

    def _decrypt(self, encrypted_token, private_key):
        """
        Decrypt the token encrypted by the Authorization Server (AS).

        Resource Server (RS)'s public key is used for encryption, and its private
        key is used for decryption. The RS's public key is exposed to the AS via a JWKS endpoint.
        Encryption Algorithm and Encoding should be configured to match between the AS
        and the RS.
        """
        try:
            decrypted_token = jose_jwe.decrypt_compact(
                encrypted_token,
                private_key,
                registry=jose_jwe.JWERegistry(
                    header_registry={
                        # Manage extra header parameters which are not part of the JWE standard
                        # but present in the encrypted token returned by node-oidc-provider
                        "iss": HeaderParameter(
                            "Issuer",
                            "str",
                        ),
                        "aud": HeaderParameter(
                            "Issuer",
                            "str",
                        ),
                    },
                    algorithms=[self._encryption_algorithm, self._encryption_encoding],
                ),
            )
        except Exception as err:
            message = "Token decryption failed"
            logger.debug("%s. Exception:", message, exc_info=True)
            raise SuspiciousOperation(message) from err

        return decrypted_token.plaintext

    def _decode(self, encoded_token, public_key_set):
        """
        Decode the token signed by the Authorization Server (AS).

        AS's private key is used for signing, and its public key is used for decoding.
        The AS public key is exposed via a JWK endpoint.
        Signing Algorithm should be configured to match between the AS and the RS.
        """
        try:
            token = jose_jwt.decode(
                encoded_token,
                public_key_set,
                algorithms=[self._signing_algorithm],
            )
        except ValueError as err:
            message = "Token decoding failed"
            logger.debug("%s. Exception:", message, exc_info=True)
            raise SuspiciousOperation(message) from err

        return token

    def _verify_claims(self, token):
        """
        Verify the claims of the token to ensure authentication security.

        By verifying these claims, we ensure that the token was issued by a
        trusted authorization server and is intended for this specific
        resource server. This prevents various types of attacks, such as
        token substitution or misuse of tokens issued for different clients.
        """
        try:
            self._introspection_claims_registry.validate(token.claims)
        except (InvalidClaimError, InvalidTokenError, MissingClaimError) as err:
            message = "Failed to validate token's claims"
            logger.debug("%s. Exception:", message, exc_info=True)
            raise SuspiciousOperation(message) from err

        return token.claims


class JWTResourceServerBackend(ResourceServerBackend):
    """
    Backend of an OAuth 2.0 resource server.

    Override the classic ResourceServerBackend to support JWT introspection
    tokens as described in the RFC https://datatracker.ietf.org/doc/rfc9701/

    For this implementation, we expect the introspection response to be
    in JWT format, signed and encrypted.
    """

    authorization_server_client_class = JWTAuthorizationServerClient

    def __init__(self):
        """Require client_id, client_secret set and authorization_server_client provided."""
        super().__init__()

        self._introspection_claims_registry = jose_jwt.JWTClaimsRegistry(
            # Validation for the `introspection_token` claim
            # iss is not mandatory here: validated in the upper JWT
            active={"essential": True},
            # scope is optional in RFC, but mandatory here, it may be missing if `active` is False
            scope={"essential": False},  # content validated in _verify_user_info
            # audience is optional in RFC, but mandatory here: "client_id" or "aud"
            # it might be missing if `active` is False
            **{settings.OIDC_RS_AUDIENCE_CLAIM: {"essential": False}},  # content validated in _verify_user_info
        )

    def _introspect(self, access_token):
        """
        Introspect an access token to the authorization server.

        We expect here the `token_introspection` claim to contain the
        JWT information to be verified:
         - iss
         - aud
         - iat

        Not implemented here:
         - introspection_str might be a JSON, not a JWE
         - introspection_str might be a JWS, not a JWE
        """
        introspection_str = self._get_introspection(access_token)

        private_key = utils.import_private_key_from_settings()
        jws = self._decrypt(introspection_str, private_key=private_key)

        try:
            public_key_set = self._authorization_server_client.import_public_keys()
        except (TypeError, ValueError, AttributeError, HTTPError) as err:
            message = "Could not get authorization server JWKS"
            logger.debug("%s. Exception:", message, exc_info=True)
            raise SuspiciousOperation(message) from err

        jwt = self._decode(jws, public_key_set)

        token_registry = jose_jwt.JWTClaimsRegistry(
            iss={"essential": True, "value": self._authorization_server_client.url},
            aud={"essential": True, "value": self._client_id},
            token_introspection={"essential": True},
        )

        try:
            token_registry.validate(jwt.claims)
        except (InvalidClaimError, InvalidTokenError, MissingClaimError) as err:
            logger.exception("JWTResourceServerBackend: %s", err)
            raise SuspiciousOperation("Failed to validate token's claims") from err

        introspection_data = jwt.claims["token_introspection"]

        return Token({}, introspection_data)


class ResourceServerImproperlyConfiguredBackend:
    """Fallback backend for improperly configured Resource Servers."""

    token_origin_audience = None

    def get_or_create_user(self, access_token, id_token, payload):
        """Indicate that the Resource Server is improperly configured."""
        raise AuthenticationFailed("Resource Server is improperly configured")

    def get_user_info_with_introspection(self, access_token):
        """Indicate that the Resource Server is improperly configured."""
        raise AuthenticationFailed("Resource Server is improperly configured")
