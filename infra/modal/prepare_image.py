"""Build the native runtime image, or import a legacy ECR image, before running GPU tasks.

Optional for the native image: Modal also builds it on first use and caches it.
"""

import argparse
import logging

from infra.modal._reference import is_native, pin_reference
from infra.modal._runner import aws_environment, prepare_runtime_image


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    reference = pin_reference()  # Validate before resolving AWS credentials.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    credentials = {}
    if not is_native(reference):
        import boto3

        credentials = aws_environment(boto3.Session())
    print(prepare_runtime_image(reference, credentials))


if __name__ == "__main__":
    main()
