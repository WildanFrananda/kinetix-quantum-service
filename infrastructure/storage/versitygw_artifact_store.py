import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from application.ports.artifact_store import ArtifactStorePort
from domain.errors import ArtifactNotFoundError


class VersityGwArtifactStore(ArtifactStorePort):
    def __init__(
        self,
        endpoint_url: str,
        bucket: str,
        region: str,
        access_key: str,
        secret_key: str,
    ) -> None:
        self._bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
            ),
        )

    def put_text(self, key: str, content: str, content_type: str) -> str:
        self._client.put_object(
            Bucket=self._bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType=content_type,
        )
        return f"s3://{self._bucket}/{key}"

    def get_text(self, key: str) -> str:
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=key)
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", ""))
            if error_code in ("NoSuchKey", "404", "NotFound"):
                raise ArtifactNotFoundError(f"Artifact not found: {key}") from exc
            raise
        body = response["Body"].read()
        return bytes(body).decode("utf-8")
