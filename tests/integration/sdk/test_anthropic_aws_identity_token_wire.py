import itertools
import json
import uuid
from typing import Final
from urllib.parse import parse_qs

import pytest

import litellm
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX
from tests.integration._support.wire import Reply, Request, wire_server

_AUDIENCE: Final = "https://api.anthropic.com"
_MESSAGE: Final = json.dumps(
    {
        "id": "msg_aws",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": "Hi there"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }
).encode()


def test_two_federation_rules_each_exchange_their_own_aws_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripted issuer accepts each AWS token once, as Anthropic does for tokens that carry a ``jti``."""
    numbers: Final = itertools.count(1)
    exchanged: Final[set[str]] = set()

    def sts(_: Request) -> Reply:
        return Reply(
            body=(
                '<GetWebIdentityTokenResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">'
                f"<GetWebIdentityTokenResult><WebIdentityToken>aws-token-{next(numbers)}</WebIdentityToken>"
                "<Expiration>2026-01-01T00:05:00Z</Expiration></GetWebIdentityTokenResult>"
                "</GetWebIdentityTokenResponse>"
            ).encode(),
            content_type="text/xml",
        )

    def anthropic(request: Request) -> Reply:
        if request.target != "/v1/oauth/token":
            return Reply(body=_MESSAGE)
        assertion: Final = json.loads(request.body)["assertion"]
        if assertion in exchanged:
            return Reply(status=401, body=b'{"error": "invalid_grant"}')
        exchanged.add(assertion)
        return Reply(
            body=json.dumps(
                {
                    "access_token": f"{ANTHROPIC_OAUTH_TOKEN_PREFIX}-{assertion}",
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }
            ).encode()
        )

    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_IDENTITY_SOURCE"):
        monkeypatch.delenv(name, raising=False)
    with wire_server(sts) as sts_wire, wire_server(anthropic) as anthropic_wire:
        monkeypatch.setenv("AWS_ENDPOINT_URL_STS", sts_wire.url)
        monkeypatch.setenv("AWS_REGION", "eu-west-1")
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "integration-id")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "integration-value")
        monkeypatch.setenv("LITELLM_ANTHROPIC_WIF_ALLOWED_HOSTS", "127.0.0.1")
        rules: Final = tuple(f"fdrl_{uuid.uuid4().hex}" for _ in range(2))
        replies: Final = [
            litellm.completion(
                model="anthropic/claude-haiku-5-5",
                messages=[{"role": "user", "content": "Say hi"}],
                api_base=anthropic_wire.url,
                anthropic_identity_token=f"oidc/aws/{_AUDIENCE}",
                anthropic_federation_rule_id=rule,
                anthropic_organization_id="org-integration",
            )
            for rule in (*rules, *rules)
        ]
        sts_requests: Final = sts_wire.drain()
        anthropic_requests: Final = anthropic_wire.drain()

    assert [reply.choices[0].message.content for reply in replies] == ["Hi there"] * 4
    assert [parse_qs(request.body.decode())["Audience.member.1"] for request in sts_requests] == [[_AUDIENCE]] * 2
    assert [request.headers["authorization"] for request in anthropic_requests if request.target == "/v1/messages"] == [
        f"Bearer {ANTHROPIC_OAUTH_TOKEN_PREFIX}-aws-token-{number}" for number in (1, 2)
    ] * 2
