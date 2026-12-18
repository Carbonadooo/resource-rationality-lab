#!/usr/bin/env bash
# Relaunch the thinking run in the first region with L4 capacity.
# us-central1 had no L4s free on 2026-12-18. Run from the repo root.
set -u
P=rrlab-cs7651-467249; B=gs://$P-runs; SA=rrlab-runner@$P.iam.gserviceaccount.com
for R in us-east4 us-west1 us-east1 us-west4 europe-west4; do
  echo "== $R"
  gcloud colab runtime-templates describe rrlab-l4 --project $P --region $R >/dev/null 2>&1 || \
  gcloud colab runtime-templates create --project $P --region $R --runtime-template-id=rrlab-l4 --display-name=rrlab-l4 \
    --machine-type=g2-standard-8 --accelerator-type=NVIDIA_L4 --accelerator-count=1 \
    --disk-type=PD_BALANCED --disk-size-gb=100 --idle-shutdown-timeout=30m || continue
  if gcloud colab executions create --project $P --region $R --display-name=rrlab-thinking-pilot \
      --notebook-runtime-template=rrlab-l4 --gcs-notebook-uri=$B/notebooks/thinking_run.ipynb \
      --gcs-output-uri=$B/executions --service-account=$SA --execution-timeout=6h; then
    echo "LAUNCHED in $R"; exit 0
  fi
done
echo "No region had an L4 free; try again in a few minutes."; exit 1
