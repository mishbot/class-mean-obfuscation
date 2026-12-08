variable "collaborator_iam_usernames" {
  description = "Personal IAM usernames for collaborators who run the project scripts."
  type        = list(string)
  default     = []
  nullable    = false

  validation {
    condition = try(
      alltrue([for name in var.collaborator_iam_usernames : can(regex("^[a-zA-Z0-9_+=,.@-]{1,64}$", name))]) &&
      length(distinct([for name in var.collaborator_iam_usernames : lower(name)])) == length(var.collaborator_iam_usernames),
      false
    )
    error_message = "Supply valid IAM usernames (1–64 characters from a–z, A–Z, 0–9, _+=,.@-) with no case-insensitive duplicates."
  }
}

resource "aws_iam_user" "collaborator" {
  for_each = toset(var.collaborator_iam_usernames)
  name     = each.key
}

resource "aws_iam_policy" "collaborator" {
  count       = length(var.collaborator_iam_usernames) == 0 ? 0 : 1
  name        = "${var.project}-collaborator"
  description = "Run project scripts using the persistent buckets and runtime image build."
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
      },
      {
        Sid      = "AuthenticateToECR"
        Effect   = "Allow"
        Action   = ["ecr:GetAuthorizationToken"]
        Resource = "*"
      },
      {
        Sid    = "DiscoverAndPullRuntimeImage"
        Effect = "Allow"
        Action = [
          "ecr:DescribeRepositories", "ecr:DescribeImages", "ecr:BatchCheckLayerAvailability",
          "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"
        ]
        Resource = aws_ecr_repository.runtime.arn
      },
      {
        Sid      = "MonitorAndStopRuntimeBuild"
        Effect   = "Allow"
        Action   = ["codebuild:BatchGetProjects", "codebuild:BatchGetBuilds", "codebuild:StopBuild"]
        Resource = aws_codebuild_project.runtime.arn
      },
      {
        Sid      = "StartRuntimeBuild"
        Effect   = "Allow"
        Action   = ["codebuild:StartBuild"]
        Resource = aws_codebuild_project.runtime.arn
        Condition = {
          Null = {
            "codebuild:source.buildspec" = "true"
            "codebuild:source.location"  = "true"
          }
        }
      },
      {
        Sid      = "ReadRuntimeBuildLogs"
        Effect   = "Allow"
        Action   = ["logs:GetLogEvents"]
        Resource = "${local.runtime_build_log_arn}:log-stream:*"
      }
    ]
  })
}

resource "aws_iam_user_policy_attachment" "collaborator" {
  for_each   = aws_iam_user.collaborator
  user       = each.value.name
  policy_arn = aws_iam_policy.collaborator[0].arn
}

resource "aws_iam_user_policy_attachment" "collaborator_sign_in" {
  for_each   = aws_iam_user.collaborator
  user       = each.value.name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/SignInLocalDevelopmentAccess"
}

resource "aws_iam_user_policy" "collaborator_credentials" {
  for_each = aws_iam_user.collaborator
  name     = "manage-own-password-and-mfa"
  user     = each.value.name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["iam:GetAccountPasswordPolicy", "iam:ListVirtualMFADevices"]
        Resource = "*"
      },
      {
        Effect = "Allow"
        Action = [
          "iam:ChangePassword", "iam:GetUser", "iam:EnableMFADevice", "iam:GetMFADevice",
          "iam:ListMFADevices", "iam:ResyncMFADevice"
        ]
        Resource = each.value.arn
      },
      {
        Effect   = "Allow"
        Action   = ["iam:CreateVirtualMFADevice"]
        Resource = "arn:${data.aws_partition.current.partition}:iam::${data.aws_caller_identity.current.account_id}:mfa/${each.key}"
      }
    ]
  })
}

output "collaborator_iam_usernames" {
  description = "Personal IAM usernames enabled for repository access."
  value       = keys(aws_iam_user.collaborator)
}

output "collaborator_sign_in_url" {
  description = "Account-specific AWS console sign-in URL for the collaborators."
  value       = length(var.collaborator_iam_usernames) == 0 ? null : "https://${data.aws_caller_identity.current.account_id}.signin.aws.amazon.com/console"
}
