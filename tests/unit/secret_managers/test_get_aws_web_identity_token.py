import itertools
from collections.abc import Callable
from pathlib import Path
from typing import Final, TypeAlias
from urllib.parse import parse_qs, urlsplit

import pytest
from botocore.awsrequest import AWSPreparedRequest, AWSResponse
from botocore.exceptions import EndpointConnectionError
from botocore.httpsession import URLLib3Session

import litellm
from litellm.llms.anthropic.wif import get_anthropic_wif_token
from litellm.secret_managers.main import get_secret, oidc_reference_kind

AUDIENCE: Final = "https://api.anthropic.com"
REFERENCE: Final = f"oidc/aws/{AUDIENCE}"
Respond: TypeAlias = Callable[[AWSPreparedRequest], AWSResponse]


class _Body:
    def __init__(self, content: bytes) -> None:
        self._content: Final = content

    def stream(self, *_: object, **__: object) -> tuple[bytes, ...]:
        return (self._content,)


def _response(request: AWSPreparedRequest, status: int, xml: str) -> AWSResponse:
    return AWSResponse(request.url, status, {"content-type": "text/xml"}, _Body(xml.encode()))


def _token_xml(token: str) -> str:
    return (
        '<GetWebIdentityTokenResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/"><GetWebIdentityTokenResult>'
        f"<WebIdentityToken>{token}</WebIdentityToken><Expiration>2026-01-01T00:05:00Z</Expiration>"
        "</GetWebIdentityTokenResult></GetWebIdentityTokenResponse>"
    )


def _error_xml(code: str, message: str) -> str:
    return (
        '<ErrorResponse xmlns="https://sts.amazonaws.com/doc/2011-06-15/">'
        f"<Error><Type>Sender</Type><Code>{code}</Code><Message>{message}</Message></Error></ErrorResponse>"
    )


class FakeAws:
    """Answers at botocore's HTTP boundary, so the endpoint, the signing, and the parsing are the real ones."""

    def __init__(self) -> None:
        self.requests: Final[list[AWSPreparedRequest]] = []
        numbers: Final = itertools.count(1)
        self.respond: Respond = lambda request: _response(request, 200, _token_xml(f"aws-token-{next(numbers)}"))

    def send(self, request: AWSPreparedRequest) -> AWSResponse:
        self.requests.append(request)
        return self.respond(request)

    def hosts(self) -> list[str | None]:
        return [urlsplit(request.url).hostname for request in self.requests]


@pytest.fixture
def aws(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeAws:
    for name in ("AWS_DEFAULT_REGION", "AWS_PROFILE", "AWS_STS_REGIONAL_ENDPOINTS", "AWS_ENDPOINT_URL_STS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "unit-test-id")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "unit-test-value")
    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    fake: Final = FakeAws()
    monkeypatch.setattr(URLLib3Session, "send", lambda _, request: fake.send(request))
    return fake


def test_asks_aws_for_a_short_lived_rs256_token_for_the_whole_audience(aws: FakeAws) -> None:
    assert get_secret(REFERENCE) == "aws-token-1"

    (request,) = aws.requests
    sent: Final = parse_qs(request.body if isinstance(request.body, str) else request.body.decode())
    assert sent["Action"] == ["GetWebIdentityToken"]
    assert sent["Audience.member.1"] == [AUDIENCE]
    assert sent["SigningAlgorithm"] == ["RS256"]
    assert 60 <= int(sent["DurationSeconds"][0]) <= 300


def test_every_read_gets_a_new_token(aws: FakeAws) -> None:
    assert [get_secret(REFERENCE) for _ in range(3)] == ["aws-token-1", "aws-token-2", "aws-token-3"]


@pytest.mark.parametrize(
    ("environment", "host"),
    [
        ({"AWS_REGION": "eu-west-1"}, "sts.eu-west-1.amazonaws.com"),
        ({"AWS_REGION": "eu-west-1", "AWS_DEFAULT_REGION": "us-west-2"}, "sts.eu-west-1.amazonaws.com"),
        ({"AWS_REGION": "", "AWS_DEFAULT_REGION": "us-west-2"}, "sts.us-west-2.amazonaws.com"),
        ({"AWS_REGION": "us-east-1", "AWS_STS_REGIONAL_ENDPOINTS": "legacy"}, "sts.us-east-1.amazonaws.com"),
        ({"AWS_REGION": "cn-north-1"}, "sts.cn-north-1.amazonaws.com.cn"),
    ],
    ids=["region", "region-beats-default", "default-region", "legacy-setting", "china-partition"],
)
def test_calls_the_regional_endpoint(
    aws: FakeAws, monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], host: str
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    get_secret(REFERENCE)

    assert aws.hosts() == [host]


def test_uses_the_region_of_the_aws_profile_when_the_environment_names_none(
    aws: FakeAws, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("AWS_REGION")
    (tmp_path / "config").write_text("[default]\nregion = ap-southeast-2\n")

    get_secret(REFERENCE)

    assert aws.hosts() == ["sts.ap-southeast-2.amazonaws.com"]


def test_a_missing_region_names_the_variable_to_set(aws: FakeAws, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_REGION")

    with pytest.raises(ValueError, match="AWS_REGION"):
        get_secret(REFERENCE)
    assert aws.requests == []


def test_an_empty_audience_is_refused_before_calling_aws(aws: FakeAws) -> None:
    with pytest.raises(ValueError, match="oidc/aws/<audience>"):
        get_secret("oidc/aws/")
    assert aws.requests == []


def test_an_unreachable_endpoint_is_reported_as_a_value_error(aws: FakeAws) -> None:
    def refuse(request: AWSPreparedRequest) -> AWSResponse:
        raise EndpointConnectionError(endpoint_url=request.url)

    aws.respond = refuse

    with pytest.raises(ValueError, match="Could not connect to the endpoint URL"):
        get_secret(REFERENCE)


def test_a_role_without_the_permission_gets_the_aws_error_in_the_401(aws: FakeAws) -> None:
    aws.respond = lambda request: _response(
        request, 403, _error_xml("AccessDenied", "not authorized to perform: sts:GetWebIdentityToken")
    )

    with pytest.raises(litellm.AuthenticationError) as raised:
        get_anthropic_wif_token(
            {
                "anthropic_identity_token": REFERENCE,
                "anthropic_federation_rule_id": "fdrl_aws_denied",
                "anthropic_organization_id": "org-aws-denied",
            },
            AUDIENCE,
            "claude-haiku-5-5",
        )

    assert "AccessDenied" in str(raised.value)
    assert "not authorized to perform: sts:GetWebIdentityToken" in str(raised.value)


def test_errors_can_name_the_reference_kind() -> None:
    assert oidc_reference_kind(REFERENCE) == "oidc/aws"
