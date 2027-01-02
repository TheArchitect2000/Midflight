#!/usr/bin/env bash
# Deploy MidFlight to one private GPU instance in your AWS account.
# Please contact us before you use this script: https://fidesinnova.io/contact.html
#
#   LARGE_BASE_URL=https://api.openai.com/v1 LARGE_MODEL=gpt-4.1 ./deploy-aws.sh
#
# Settings (environment variables, all optional):
#   STACK_NAME      default midflight
#   AWS_REGION      default: your AWS CLI region
#   INSTANCE_TYPE   default g6.xlarge (NVIDIA L4, 24 GB)
#   PROBE           default qwen2.5-7b-math          SMALL_MODEL  default: the probe's model
#   ALPHA           default 0.05                     ON_FLAG      forward (default) or flag
#   LARGE_BASE_URL, LARGE_MODEL   your large model (OpenAI-compatible); needed for ON_FLAG=forward
#   IMAGE_URI       default ghcr.io/thearchitect2000/midflight:0.2.0
#   HF_TOKEN        only for gated Hugging Face models
#
# It creates: one EC2 GPU instance with an encrypted disk, a security group with no inbound rules,
# an IAM role that can read only its own secrets, and Secrets Manager secrets for the keys.
# Remove everything with ./destroy-aws.sh.
set -euo pipefail
cd "$(dirname "$0")"

STACK_NAME=${STACK_NAME:-midflight}
REGION=${AWS_REGION:-$(aws configure get region || true)}
REGION=${REGION:-us-east-1}
INSTANCE_TYPE=${INSTANCE_TYPE:-g6.xlarge}
ON_FLAG=${ON_FLAG:-forward}
IMAGE_URI=${IMAGE_URI:-ghcr.io/thearchitect2000/midflight:0.2.0}

command -v aws >/dev/null || { echo "Install the AWS CLI first: https://aws.amazon.com/cli/"; exit 1; }
ACCOUNT=$(aws sts get-caller-identity --query Account --output text) || { echo "AWS CLI is not signed in (aws configure / aws sso login)"; exit 1; }

if [ "$ON_FLAG" = forward ] && { [ -z "${LARGE_BASE_URL:-}" ] || [ -z "${LARGE_MODEL:-}" ]; }; then
  echo "ON_FLAG=forward needs LARGE_BASE_URL and LARGE_MODEL (or set ON_FLAG=flag)"; exit 1
fi

case "$INSTANCE_TYPE" in
  g6.xlarge) PRICE="about \$0.80" ;; g6.2xlarge) PRICE="about \$0.98" ;;
  g5.xlarge) PRICE="about \$1.01" ;; g5.2xlarge) PRICE="about \$1.21" ;;
  g6e.xlarge) PRICE="about \$1.86" ;; *) PRICE="see the EC2 price list" ;;
esac

cat <<MSG

MidFlight will be deployed to:
  account $ACCOUNT, region $REGION, stack $STACK_NAME
  instance $INSTANCE_TYPE, $PRICE per hour on demand (us-east-1 price; other regions differ)
  plus a 100 GB disk (about \$8 per month) and Secrets Manager (\$0.40 per secret per month)

The instance is billed every hour it runs, busy or idle. Remove it with ./destroy-aws.sh.
MSG
read -r -p "Type yes to continue: " OK
[ "$OK" = yes ] || { echo "Stopped. Nothing was created."; exit 0; }

secret() {   # secret NAME VALUE -> ARN (create or update)
  local name="$STACK_NAME/$1" arn
  if arn=$(aws secretsmanager describe-secret --region "$REGION" --secret-id "$name" --query ARN --output text 2>/dev/null); then
    aws secretsmanager put-secret-value --region "$REGION" --secret-id "$arn" --secret-string "$2" >/dev/null
  else
    arn=$(aws secretsmanager create-secret --region "$REGION" --name "$name" --secret-string "$2" \
          --tags Key=app,Value=midflight --query ARN --output text)
  fi
  echo "$arn"
}

SERVICE_KEY=$(openssl rand -hex 24)
SERVICE_ARN=$(secret midflight-api-key "$SERVICE_KEY")
LARGE_ARN=""
if [ "$ON_FLAG" = forward ]; then
  read -r -s -p "API key for your large model (press Enter if it needs none): " LARGE_KEY; echo
  [ -n "$LARGE_KEY" ] && LARGE_ARN=$(secret large-api-key "$LARGE_KEY")
  unset LARGE_KEY
fi
HF_ARN=""
[ -n "${HF_TOKEN:-}" ] && HF_ARN=$(secret hf-token "$HF_TOKEN")

echo "Creating the stack (about 5 minutes)..."
aws cloudformation deploy --region "$REGION" --stack-name "$STACK_NAME" \
  --template-file midflight.yaml --capabilities CAPABILITY_IAM --tags app=midflight \
  --parameter-overrides \
    InstanceType="$INSTANCE_TYPE" ImageUri="$IMAGE_URI" \
    SmallModel="${SMALL_MODEL:-}" Probe="${PROBE:-qwen2.5-7b-math}" Alpha="${ALPHA:-0.05}" OnFlag="$ON_FLAG" \
    LargeBaseUrl="${LARGE_BASE_URL:-}" LargeModel="${LARGE_MODEL:-}" \
    LargeKeySecretArn="$LARGE_ARN" ServiceKeySecretArn="$SERVICE_ARN" HfTokenSecretArn="$HF_ARN"

CONNECT=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK_NAME" \
  --query "Stacks[0].Outputs[?OutputKey=='Connect'].OutputValue" --output text)

cat <<MSG

Done. The server downloads the small model on first start (5 to 10 minutes for a 7B model).

1. Connect (needs the Session Manager plugin for the AWS CLI:
   https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager-working-with-install-plugin.html):
   $CONNECT

2. In another terminal, check it is ready, then send a request:
   curl -s localhost:8000/readyz
   curl -s localhost:8000/v1/chat/completions -H "Authorization: Bearer \$MIDFLIGHT_API_KEY" \\
     -H "Content-Type: application/json" \\
     -d '{"model":"midflight","messages":[{"role":"user","content":"What is 17 * 23?"}]}'

Your MidFlight API key is stored in Secrets Manager as $STACK_NAME/midflight-api-key:
   export MIDFLIGHT_API_KEY=\$(aws secretsmanager get-secret-value --region $REGION --secret-id $STACK_NAME/midflight-api-key --query SecretString --output text)

Remove everything when you are done:  ./destroy-aws.sh
MSG
