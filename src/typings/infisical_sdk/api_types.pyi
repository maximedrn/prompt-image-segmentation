"""Types used by the Infisical Python SDK startup integration."""

class BaseSecret:
    """One named secret returned by the SDK."""

    secretKey: str
    secretValue: str

class ListSecretsResponse:
    """A response containing the requested secrets."""

    secrets: list[BaseSecret]

__all__ = ["BaseSecret", "ListSecretsResponse"]
