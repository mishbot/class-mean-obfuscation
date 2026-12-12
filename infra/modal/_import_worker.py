"""Import worker with a stable package name for Modal serialization."""

from pathlib import Path


def execute_import(source_path, bucket, name, source):
    import logging
    import boto3
    from botocore.config import Config
    from infra.modal._runner import configure_aws
    from provisioning.model_import import import_model

    configure_aws()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s3 = boto3.client("s3", config=Config(retries={"mode": "standard", "max_attempts": 5}))
    uri = import_model(s3, Path("/source-volume") / source_path.lstrip("/"), bucket,
                       name=name, source=source)
    logging.info("Checkpoint copied to %s.", uri)
    return uri

