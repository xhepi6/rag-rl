#!/usr/bin/env bash
# First deploy of the Rilindja app to a VPS. Run from the repo root:
#   DEPLOY_HOST=myvps PAGES_BUCKET=my-pages-bucket bash deploy/first-deploy.sh
# DEPLOY_HOST is an ssh host (an alias from ~/.ssh/config works). Fill in deploy/iam-query-policy.json first.
# Safe to re-run: it never creates a second AWS key if the server .env already has one.
# Secrets are piped straight to the server and never printed.
set -euo pipefail

HOST=${DEPLOY_HOST:?set DEPLOY_HOST to the ssh host of the server}
DIR=/opt/apps/rag-rl
IAM_USER=rilindja-query
FTS=${FTS:-data/v2/fts.sqlite}
INDEX=${INDEX:-rilindja-bge-m3-v2}
PAGES_BUCKET=${PAGES_BUCKET:?set PAGES_BUCKET to the private bucket with the page scans}
REF=${REF:-HEAD}

cd "$(dirname "$0")/.."
[ -f "$FTS" ] || { echo "$FTS missing: run 'uv run python -m pipeline.cli fts --out data/v2'"; exit 1; }
grep -q '^OPENROUTER_API_KEY=sk-or-' .env || { echo "OPENROUTER_API_KEY missing in .env"; exit 1; }

echo "== 1/5 Read-only AWS user (free)"
if ! aws iam get-user --user-name "$IAM_USER" >/dev/null 2>&1; then
  aws iam create-user --user-name "$IAM_USER" --query 'User.Arn' --output text
fi
aws iam put-user-policy --user-name "$IAM_USER" --policy-name query-rilindja \
  --policy-document file://deploy/iam-query-policy.json
ssh "$HOST" "mkdir -p $DIR/data && touch $DIR/.env && chmod 600 $DIR/.env"
if ssh "$HOST" "grep -q '^AWS_ACCESS_KEY_ID=' $DIR/.env"; then
  echo "server .env already has AWS keys, not creating another"
else
  aws iam create-access-key --user-name "$IAM_USER" \
    --query 'AccessKey.[AccessKeyId,SecretAccessKey]' --output text |
    ssh "$HOST" "read -r id secret && printf 'AWS_ACCESS_KEY_ID=%s\nAWS_SECRET_ACCESS_KEY=%s\nAWS_REGION=us-east-1\n' \"\$id\" \"\$secret\" >> $DIR/.env"
  echo "AWS keys written to $HOST:$DIR/.env"
fi

echo "== 2/5 OpenRouter key and limits"
ssh "$HOST" "sed -i '/^OPENROUTER_API_KEY=/d;/^LLM_MODEL=/d;/^VECTOR_INDEX=/d;/^PAGES_BUCKET=/d' $DIR/.env && echo VECTOR_INDEX=$INDEX >> $DIR/.env && echo PAGES_BUCKET=$PAGES_BUCKET >> $DIR/.env"
grep -E '^(OPENROUTER_API_KEY|LLM_MODEL)=' .env | ssh "$HOST" "cat >> $DIR/.env"
ssh "$HOST" "grep -q '^DAILY_QUESTION_CAP=' $DIR/.env || printf 'RATE_LIMIT_PER_MINUTE=6\nDAILY_QUESTION_CAP=60\n' >> $DIR/.env"
ssh "$HOST" "cut -d= -f1 $DIR/.env | tr '\n' ' '; echo"

echo "== 3/5 Source and keyword index"
ssh "$HOST" "rm -rf $DIR/src && mkdir $DIR/src"
git archive --format=tar "$REF" | ssh "$HOST" "tar -x -C $DIR/src"
# Copy under a temporary name, then swap: the live app never reads a half-copied file.
# SKIP_FTS=1 keeps the server's index: a code-only deploy then takes minutes, not ~45.
if [ "${SKIP_FTS:-}" = 1 ]; then
  echo "SKIP_FTS=1: keeping the server's keyword index"
else
  scp -q "$FTS" "$HOST:$DIR/data/fts.sqlite.tmp"
  ssh "$HOST" "mv $DIR/data/fts.sqlite.tmp $DIR/data/fts.sqlite"
fi
ssh "$HOST" "ls -lh $DIR/data/fts.sqlite"

echo "== 4/5 Build images and start"
ssh "$HOST" "set -e; cd $DIR
  docker build -q -t rilindja-api:live -f src/Dockerfile.api src
  cp src/deploy/docker-compose.yml docker-compose.yml
  # --force-recreate: a file bind mount keeps the old inode after mv.
  # --remove-orphans: removes containers dropped from the file (the old Streamlit UI).
  docker compose up -d --force-recreate --remove-orphans
  for i in \$(seq 1 30); do
    [ \"\$(docker inspect -f '{{.State.Health.Status}}' rilindja-api)\" = healthy ] && break; sleep 2
  done
  docker compose ps
  docker exec rilindja-web .venv/bin/python -c \"import httpx; print(httpx.get('http://rilindja-api:8000/health').json())\"
  free -m | head -2"

echo "== 5/5 Done: https://rilindja.xhepi.dev (Caddy routes it to rilindja-web)"
