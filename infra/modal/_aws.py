"""AWS access for Modal workers, without importing Modal.

Local commands call aws_environment() to choose what workers receive; workers call
configure_aws() before creating boto3 clients.
"""

import os
import re

ROLE_VARIABLE = "CS182_MODAL_ROLE_ARN"
ROLE_ARN = re.compile(r"arn:aws[a-z-]*:iam::\d{12}:role/[\w+=,.@/-]{1,512}")
ACCESS_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN")


def aws_environment(session):
    """AWS settings for Modal workers.

    With CS182_MODAL_ROLE_ARN set, workers assume that IAM role through Modal's OIDC
    identity token (see configure_aws), so no keys leave the workstation and long jobs
    keep refreshing credentials. Otherwise the current local credentials are frozen for
    this invocation only.
    """
    role = os.environ.get(ROLE_VARIABLE, "")
    if not role:
        return frozen_aws_environment(session)
    if not ROLE_ARN.fullmatch(role):
        raise ValueError(f"{ROLE_VARIABLE} must be an IAM role ARN, for example "
                         "arn:aws:iam::123456789012:role/cs182-cddr-modal-worker")
    region = session.region_name or os.environ.get("AWS_REGION") or "us-east-1"
    return {"AWS_ROLE_ARN": role, "AWS_REGION": region, "AWS_DEFAULT_REGION": region}


def configure_aws():
    """Worker side: let boto3 assume the OIDC role with Modal's refreshed identity token.

    Call before creating any boto3 client. boto3 rereads the token file whenever it
    refreshes the role's credentials, so jobs can outlive one set of credentials.
    Subprocesses inherit the variables. Does nothing when keys were forwarded instead.
    """
    if not os.environ.get("AWS_ROLE_ARN"):
        return
    token_file = os.environ.get("MODAL_IDENTITY_TOKEN_FILE")
    if not token_file:
        raise RuntimeError("AWS_ROLE_ARN is set, but Modal provided no OIDC identity token file.")
    os.environ["AWS_WEB_IDENTITY_TOKEN_FILE"] = token_file
    os.environ.setdefault("AWS_ROLE_SESSION_NAME", "cs182-modal-worker")


def frozen_aws_environment(session):
    """Freeze the current local credential chain for this invocation only."""
    credentials = session.get_credentials()
    if credentials is None:
        raise ValueError("No AWS credentials found. Source infra/scripts/aws-login.sh first.")
    frozen = credentials.get_frozen_credentials()
    region = session.region_name or os.environ.get("AWS_REGION") or "us-east-1"
    values = {
        "AWS_ACCESS_KEY_ID": frozen.access_key,
        "AWS_SECRET_ACCESS_KEY": frozen.secret_key,
        "AWS_REGION": region,
        "AWS_DEFAULT_REGION": region,
    }
    if frozen.token:
        values["AWS_SESSION_TOKEN"] = frozen.token
    return values
