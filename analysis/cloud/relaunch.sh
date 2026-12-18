#!/usr/bin/env bash
# Relaunch the thinking run wherever a GPU is actually free. Run from the repo root.
# `executions create` returns as soon as the job is accepted; a GPU shortage only
# shows up a minute or two later as JOB_STATE_FAILED, so each attempt waits for the
# job to reach RUNNING before declaring success. L4 regions first, then T4 (fp16).
set -u
P=rrlab-cs7651-467249; B=gs://$P-runs; SA=rrlab-runner@$P.iam.gserviceaccount.com
TRIES="l4:us-west1 l4:us-east1 l4:us-west4 l4:europe-west4 l4:us-central1 l4:us-east4
       t4:us-central1 t4:us-east1 t4:us-west1 t4:us-east4"
template() {  # $1 kind, $2 region
  local id=rrlab-$1
  gcloud colab runtime-templates describe $id --project $P --region $2 >/dev/null 2>&1 && return 0
  if [ "$1" = l4 ]; then hw="--machine-type=g2-standard-8 --accelerator-type=NVIDIA_L4"
  else hw="--machine-type=n1-standard-8 --accelerator-type=NVIDIA_TESLA_T4"; fi
  gcloud colab runtime-templates create --project $P --region $2 --runtime-template-id=$id \
    --display-name=$id $hw --accelerator-count=1 --disk-type=PD_BALANCED --disk-size-gb=100 \
    --idle-shutdown-timeout=30m
}
for t in $TRIES; do
  kind=${t%%:*}; R=${t##*:}; echo "== $kind in $R"
  template $kind $R || continue
  out=$(gcloud colab executions create --project $P --region $R --display-name=rrlab-thinking-pilot \
      --notebook-runtime-template=rrlab-$kind --gcs-notebook-uri=$B/notebooks/thinking_run.ipynb \
      --gcs-output-uri=$B/executions --service-account=$SA --execution-timeout=6h --format="value(name)" 2>&1) || { echo "$out"; continue; }
  id=$(echo "$out" | grep -o 'notebookExecutionJobs/[0-9]*' | tail -1 | cut -d/ -f2)
  [ -z "$id" ] && id=$(gcloud colab executions list --project $P --region $R --sort-by=~createTime --limit=1 --format="value(name.basename())")
  echo "   job $id, waiting for a machine..."
  for i in $(seq 1 60); do
    st=$(gcloud colab executions describe $id --project $P --region $R --format="value(jobState)" 2>/dev/null)
    case $st in
      JOB_STATE_RUNNING|JOB_STATE_SUCCEEDED) echo "LAUNCHED: $kind in $R (job $id)"; exit 0 ;;
      JOB_STATE_FAILED|JOB_STATE_CANCELLED) echo "   $st: $(gcloud colab executions describe $id --project $P --region $R --format='value(status.message)' 2>/dev/null | cut -c1-120)"; break ;;
    esac
    sleep 20
  done
done
echo "No GPU free anywhere in the list; try again later."; exit 1
