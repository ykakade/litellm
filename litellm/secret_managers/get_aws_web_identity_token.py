import os
from typing import TYPE_CHECKING, Final

from litellm.litellm_core_utils.optional_imports import ensure_optional_import

if TYPE_CHECKING:
    from types_boto3_sts import STSClient

_TOKEN_LIFETIME_SECONDS: Final = 300
_CONNECT_TIMEOUT_SECONDS: Final = 5
_READ_TIMEOUT_SECONDS: Final = 10
_MAX_ATTEMPTS: Final = 3


def _regional_sts_client() -> "STSClient":
    ensure_optional_import("boto3")
    import boto3
    from botocore.config import Config
    from botocore.session import get_session

    botocore_session: Final = get_session()
    # GetWebIdentityToken does not exist on the global endpoint AWS_STS_REGIONAL_ENDPOINTS=legacy selects
    botocore_session.set_config_variable("sts_regional_endpoints", "regional")
    session: Final = boto3.Session(
        botocore_session=botocore_session,
        region_name=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or None,
    )
    if not session.region_name:
        raise ValueError("AWS OIDC provider needs a region. Set AWS_REGION or AWS_DEFAULT_REGION")
    return session.client(  # pyright: ignore[reportUnknownMemberType]  # the stubs overload only the installed services
        "sts",
        config=Config(
            connect_timeout=_CONNECT_TIMEOUT_SECONDS,
            read_timeout=_READ_TIMEOUT_SECONDS,
            retries={"total_max_attempts": _MAX_ATTEMPTS},
        ),
    )


def get_aws_web_identity_token(audience: str) -> str:
    """Never cached: AWS puts a ``jti`` in every token, and a relying party such as Anthropic accepts each one once.

    https://docs.aws.amazon.com/STS/latest/APIReference/API_GetWebIdentityToken.html
    """
    ensure_optional_import("botocore")
    from botocore.exceptions import BotoCoreError, ClientError

    if not audience:
        raise ValueError("AWS OIDC provider needs an audience. Use oidc/aws/<audience>")
    try:
        response: Final = _regional_sts_client().get_web_identity_token(
            Audience=[audience],
            SigningAlgorithm="RS256",
            DurationSeconds=_TOKEN_LIFETIME_SECONDS,
        )
    except (BotoCoreError, ClientError) as error:
        raise ValueError(f"AWS OIDC provider failed: {error}") from error
    return response["WebIdentityToken"]
