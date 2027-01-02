#!/usr/bin/env bash
# Remove a MidFlight deployment: the stack (instance, disk, role, security group) and its secrets.
set -euo pipefail
STACK_NAME=${STACK_NAME:-midflight}
REGION=${AWS_REGION:-$(aws configure get region || true)}
REGION=${REGION:-us-east-1}
read -r -p "Delete stack $STACK_NAME and its secrets in $REGION? Type yes: " OK
[ "$OK" = yes ] || { echo "Stopped. Nothing was deleted."; exit 0; }
aws cloudformation delete-stack --region "$REGION" --stack-name "$STACK_NAME"
echo "Waiting for the stack to be deleted..."
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$STACK_NAME"
for s in midflight-api-key large-api-key hf-token; do
  aws secretsmanager delete-secret --region "$REGION" --secret-id "$STACK_NAME/$s" \
    --force-delete-without-recovery >/dev/null 2>&1 && echo "deleted secret $STACK_NAME/$s" || true
done
echo "Done. Nothing from this deployment is left running."
