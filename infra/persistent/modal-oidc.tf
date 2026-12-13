# Let Modal containers in the listed workspaces assume an S3 role through Modal's OIDC
# identity tokens, instead of receiving forwarded AWS keys. See infra/modal/README.md.

variable "modal_workspace_ids" {
  description = "Modal workspace IDs (ac-...) whose containers may assume the worker role. Empty creates no OIDC resources."
  type        = list(string)
  default     = []
  nullable    = false

  validation {
    condition = try(
      alltrue([for id in var.modal_workspace_ids : can(regex("^ac-[A-Za-z0-9]{1,64}$", id))]) &&
      length(distinct(var.modal_workspace_ids)) == length(var.modal_workspace_ids),
      false
    )
    error_message = "Supply distinct Modal workspace IDs of the form ac-<letters and digits>."
  }
}

locals {
  modal_oidc_enabled = length(var.modal_workspace_ids) > 0
}

resource "aws_iam_openid_connect_provider" "modal" {
  count          = local.modal_oidc_enabled ? 1 : 0
  url            = "https://oidc.modal.com"
  client_id_list = ["oidc.modal.com"]
}

resource "aws_iam_role" "modal_worker" {
  count       = local.modal_oidc_enabled ? 1 : 0
  name        = "${var.project}-modal-worker"
  description = "Assumed by Modal containers in the project's workspaces to read and write the project buckets."
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "ModalWorkspaces"
      Effect    = "Allow"
      Principal = { Federated = aws_iam_openid_connect_provider.modal[0].arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = { "oidc.modal.com:aud" = "oidc.modal.com" }
        StringLike   = { "oidc.modal.com:sub" = [for id in var.modal_workspace_ids : "modal:workspace_id:${id}:*"] }
      }
    }]
  })
}

resource "aws_iam_role_policy" "modal_worker" {
  count = local.modal_oidc_enabled ? 1 : 0
  name  = "project-buckets"
  role  = aws_iam_role.modal_worker[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ListProjectBuckets"
        Effect   = "Allow"
        Action   = ["s3:ListBucket"]
        Resource = [for bucket in aws_s3_bucket.storage : bucket.arn]
      },
      {
        Sid      = "ReadWriteProjectObjects"
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"]
        Resource = [for bucket in aws_s3_bucket.storage : "${bucket.arn}/*"]
      }
    ]
  })
}

output "modal_worker_role_arn" {
  description = "Set CS182_MODAL_ROLE_ARN to this value so Modal workers use OIDC instead of forwarded keys."
  value       = local.modal_oidc_enabled ? aws_iam_role.modal_worker[0].arn : null
}
