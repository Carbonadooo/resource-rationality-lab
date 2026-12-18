#!/usr/bin/env bash
# One-time cloud setup for the level C thinking run, then launch it.
# Creates an isolated project (delete it afterwards to stop all billing):
#   gcloud projects delete "$PROJECT"
# Usage, from the repository root:  bash analysis/cloud/setup_and_launch.sh
set -euo pipefail
BILLING=019987-FCBB90-DEF034
REGION=us-central1
PROJECT=${PROJECT:-rrlab-cs7651-$(openssl rand -hex 3)}
BUCKET=gs://$PROJECT-runs
SA=rrlab-runner@$PROJECT.iam.gserviceaccount.com
ME=$(gcloud config get-value account 2>/dev/null)
cd "$(dirname "$0")/../.."

echo "== Project $PROJECT"
gcloud projects describe "$PROJECT" >/dev/null 2>&1 || gcloud projects create "$PROJECT" --name="RR Lab coursework"
gcloud billing projects link "$PROJECT" --billing-account="$BILLING" >/dev/null
gcloud services enable aiplatform.googleapis.com compute.googleapis.com storage.googleapis.com \
  dataform.googleapis.com billingbudgets.googleapis.com iam.googleapis.com --project "$PROJECT"

echo "== \$10 budget alert (alerts at 50/90/100%; it notifies, the 6 h job timeout is the hard stop)"
if gcloud billing budgets list --billing-account="$BILLING" --billing-project="$PROJECT" \
     --format="value(displayName)" | grep -qx "$PROJECT cap"; then echo "budget exists"; else
gcloud billing budgets create --billing-account="$BILLING" --display-name="$PROJECT cap" \
  --budget-amount=10USD --filter-projects="projects/$PROJECT" \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 --threshold-rule=percent=1.0 \
  --billing-project="$PROJECT"
fi

echo "== Bucket and runner service account"
gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "$BUCKET" --project "$PROJECT" --location "$REGION" --uniform-bucket-level-access
if ! gcloud iam service-accounts describe "$SA" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud iam service-accounts create rrlab-runner --project "$PROJECT" --display-name="RR Lab notebook runner"
  sleep 10  # let the new service account propagate
fi
for role in roles/aiplatform.user roles/storage.objectAdmin roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role="$role" --condition=None -q >/dev/null
done
gcloud iam service-accounts add-iam-policy-binding "$SA" --project "$PROJECT" \
  --member="user:$ME" --role=roles/iam.serviceAccountUser -q >/dev/null

echo "== Runtime template: 1x NVIDIA L4 on g2-standard-8"
gcloud colab runtime-templates describe rrlab-l4 --project "$PROJECT" --region "$REGION" >/dev/null 2>&1 || \
gcloud colab runtime-templates create --project "$PROJECT" --region "$REGION" \
  --runtime-template-id=rrlab-l4 --display-name=rrlab-l4 \
  --machine-type=g2-standard-8 --accelerator-type=NVIDIA_L4 --accelerator-count=1 \
  --disk-type=PD_BALANCED --disk-size-gb=100 --idle-shutdown-timeout=30m

echo "== Upload notebook and launch (6 h timeout)"
sed "s|__BUCKET__|$BUCKET|" analysis/cloud/thinking_run.ipynb > /tmp/rrlab_thinking_run.ipynb
gcloud storage cp /tmp/rrlab_thinking_run.ipynb "$BUCKET/notebooks/thinking_run.ipynb"
gcloud colab executions create --project "$PROJECT" --region "$REGION" \
  --display-name=rrlab-thinking-pilot \
  --notebook-runtime-template=rrlab-l4 \
  --gcs-notebook-uri="$BUCKET/notebooks/thinking_run.ipynb" \
  --gcs-output-uri="$BUCKET/executions" \
  --service-account="$SA" --execution-timeout=6h

echo "PROJECT=$PROJECT" > analysis/cloud/project.env
echo "Done. Project: $PROJECT  Bucket: $BUCKET"
