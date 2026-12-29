#!/usr/bin/env bash
# Run the labs on a real T4 inside Google's Colab GPU runtime image, then delete everything.
#
# CI and colab.yml have no GPU. This rents one AWS g4dn.xlarge (a Tesla T4, ~$0.60/h; a run
# takes about half an hour), and inside the Colab image, limited to a Colab T4 runtime's
# 2 vCPUs and 12GB of RAM, does two things:
#
#   1. tools/colab_check.sh: the version check and the whole suite in CI mode, on CUDA;
#   2. each solution with its real room model, printing slow cells, seconds and peak GPU memory.
#
#   AWS_PROFILE=... AWS_REGION=... tools/gpu_check.sh [--save] [solution.ipynb ...]
#
# With no notebooks, every solution except the template and the control hackathon (which calls
# a paid API). --save copies the solutions back with their T4 outputs, ready to commit.
# The log is kept in gpu_check.log.
#
# Needs: the aws CLI logged in with EC2 rights, ssh, and quota for one G instance (4 vCPUs of
# "Running On-Demand G and VT instances") in the region. Runs the committed HEAD, not the
# working tree.
#
# It creates a key pair, a security group that admits SSH from this machine's public IP only,
# and one instance, all named after the run and tagged Project=fast-gpu-check. This run's are
# removed on exit, error or Ctrl-C, and the script then counts what is left. If this machine dies mid-run, the instance
# terminates itself after MAX_MINUTES; the key pair and security group (free) are then removed by
#   tools/gpu_check.sh --cleanup
# which removes everything carrying the tag in the region, whichever run made it.
set -euo pipefail

: "${AWS_REGION:?set AWS_REGION, e.g. eu-west-3}"
export AWS_REGION AWS_PAGER=""
INSTANCE_TYPE=${INSTANCE_TYPE:-g4dn.xlarge}
MAX_MINUTES=${MAX_MINUTES:-180}
case $AWS_REGION in
    eu-*) mirror=europe-docker ;;
    ap-* | me-*) mirror=asia-docker ;;
    *) mirror=us-docker ;;
esac
IMAGE=${COLAB_IMAGE:-$mirror.pkg.dev/colab-images/public/runtime:latest}
TAG_KEY=Project TAG_VALUE=fast-gpu-check
KEYDIR="" RUN=""
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

remaining() {
    local filter="Name=tag:$TAG_KEY,Values=$TAG_VALUE"
    echo "left in $AWS_REGION tagged $TAG_VALUE:" \
        "instances $(aws ec2 describe-instances --filters "$filter" Name=instance-state-name,Values=pending,running,stopping,stopped --query 'length(Reservations[].Instances[])' --output text)," \
        "volumes $(aws ec2 describe-volumes --filters "$filter" --query 'length(Volumes)' --output text)," \
        "security groups $(aws ec2 describe-security-groups --filters "$filter" --query 'length(SecurityGroups)' --output text)," \
        "key pairs $(aws ec2 describe-key-pairs --filters "$filter" --query 'length(KeyPairs)' --output text)"
}

# Removes this run's resources, found by its Name tag. With no run (--cleanup), removes
# everything carrying the project tag, which clears what an interrupted run left behind.
cleanup() {
    set +e
    trap - EXIT
    trap '' INT TERM HUP # a second Ctrl-C must not cut the teardown short
    echo "--- tearing down"
    local filter="Name=tag:$TAG_KEY,Values=$TAG_VALUE" ids
    [ -n "$RUN" ] && filter="Name=tag:Name,Values=$RUN"
    ids=$(aws ec2 describe-instances --filters "$filter" Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down --query 'Reservations[].Instances[].InstanceId' --output text)
    if [ -n "$ids" ]; then
        # shellcheck disable=SC2086
        aws ec2 terminate-instances --instance-ids $ids > /dev/null && aws ec2 wait instance-terminated --instance-ids $ids
    fi
    for sg in $(aws ec2 describe-security-groups --filters "$filter" --query 'SecurityGroups[].GroupId' --output text); do
        aws ec2 delete-security-group --group-id "$sg" > /dev/null
    done
    for key in $(aws ec2 describe-key-pairs --filters "$filter" --query 'KeyPairs[].KeyName' --output text); do
        aws ec2 delete-key-pair --key-name "$key" > /dev/null
    done
    [ -n "$KEYDIR" ] && rm -rf "$KEYDIR"
    remaining
}

SAVE=0
case ${1:-} in
    --cleanup) cleanup; exit 0 ;;
    --save) SAVE=1; shift ;;
esac
if [ $# -gt 0 ]; then
    NOTEBOOKS=("$@")
else
    mapfile -t NOTEBOOKS < <(git ls-files 'src/day*/**/solution.ipynb' | grep -v control-hackathon)
fi

aws sts get-caller-identity > /dev/null || { echo "aws CLI is not logged in"; exit 1; }
if [ $SAVE = 1 ] && [ -n "$(git status --porcelain -- "${NOTEBOOKS[@]}")" ]; then
    echo "--save would overwrite uncommitted changes to these notebooks; commit or stash them first"
    exit 1
fi
RUN=fast-gpu-check-$(date +%Y%m%d-%H%M%S)
KEYDIR=$(mktemp -d)
TAGS="{Key=$TAG_KEY,Value=$TAG_VALUE},{Key=Name,Value=$RUN}"
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

echo "--- launching $INSTANCE_TYPE in $AWS_REGION as $RUN"
MY_IP=$(curl -fsS https://checkip.amazonaws.com)
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
AMI=$(aws ec2 describe-images --owners amazon --filters 'Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)*' Name=state,Values=available --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
if [ "$VPC" = None ] || [ "$AMI" = None ]; then
    echo "no default VPC ($VPC) or no Deep Learning Base AMI ($AMI) in $AWS_REGION"
    exit 1
fi
aws ec2 create-key-pair --key-name "$RUN" --key-type ed25519 --tag-specifications "ResourceType=key-pair,Tags=[$TAGS]" --query KeyMaterial --output text > "$KEYDIR/key.pem"
chmod 600 "$KEYDIR/key.pem"
SG=$(aws ec2 create-security-group --group-name "$RUN" --description "FAST GPU check: SSH from one address" --vpc-id "$VPC" --tag-specifications "ResourceType=security-group,Tags=[$TAGS]" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MY_IP/32" > /dev/null
echo "SSH open to $MY_IP only"
# The Colab GPU image is ~20GB compressed and Docker keeps it packed and unpacked: 250GB disk.
# The instance powers itself off after MAX_MINUTES, and powering off terminates it.
printf '#!/bin/bash\nshutdown -h +%s\n' "$MAX_MINUTES" > "$KEYDIR/user-data"
INSTANCE=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" --key-name "$RUN" --security-group-ids "$SG" \
    --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=250,VolumeType=gp3,DeleteOnTermination=true}' \
    --instance-initiated-shutdown-behavior terminate --user-data "file://$KEYDIR/user-data" \
    --tag-specifications "ResourceType=instance,Tags=[$TAGS]" "ResourceType=volume,Tags=[$TAGS]" \
    --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --instance-ids "$INSTANCE"
IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
SSH=(ssh -i "$KEYDIR/key.pem" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$KEYDIR/known_hosts" -o ConnectTimeout=10 -o ServerAliveInterval=30 "ubuntu@$IP")
for _ in $(seq 60); do "${SSH[@]}" true 2> /dev/null && break; sleep 5; done

echo "--- copying HEAD and pulling $IMAGE (several minutes)"
"${SSH[@]}" 'mkdir -p repo'
git archive HEAD | "${SSH[@]}" 'tar -x -C repo'
"${SSH[@]}" 'cat > repo/.gpu_run.sh' << 'INNER'
#!/bin/bash
# Inside the Colab image, on the instance.
set -uo pipefail
cd /repo
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
bash tools/colab_check.sh
echo "RESULT ci-mode suite on CUDA rc=$?"
export PYDEVD_DISABLE_FILE_VALIDATION=1
for nb in "$@"; do
    echo "--- $nb, room model"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > /tmp/mem.log &
    monitor=$!
    start=$(date +%s)
    python tools/save_outputs.py "$nb" 2>&1 | grep -v IPKernelApp | tail -40
    rc=${PIPESTATUS[0]}
    kill $monitor
    echo "RESULT $nb rc=$rc seconds=$(($(date +%s) - start)) peak_gpu_mb=$(sort -n /tmp/mem.log | tail -1)"
done
INNER
"${SSH[@]}" "docker pull -q $IMAGE > /dev/null"

echo "--- running"
# A crashed container must still reach the summary below, so don't stop on its exit status.
"${SSH[@]}" "docker run --rm --gpus=all --cpus=2 --memory=12g --shm-size=2g -v \$HOME/repo:/repo -w /repo --entrypoint bash $IMAGE /repo/.gpu_run.sh ${NOTEBOOKS[*]}" | tee gpu_check.log || true

if [ $SAVE = 1 ]; then
    "${SSH[@]}" "cd repo && sudo tar -c ${NOTEBOOKS[*]}" | tar -x
    echo "--- saved T4 outputs into the working tree; read them before committing"
fi
echo "--- results"
grep '^RESULT' gpu_check.log || true
# One line for the suite and one per notebook, every one with rc=0, or the run failed.
[ "$(grep -c '^RESULT.* rc=0' gpu_check.log)" -eq $((${#NOTEBOOKS[@]} + 1)) ]
