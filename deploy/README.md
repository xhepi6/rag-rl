# Deploying to operavps

Nothing here runs automatically. Every step changes the server, AWS or DNS, so do each one only after the owner approves it.

## What runs

| Container | Image | RAM cap | Reachable from |
|---|---|---|---|
| `rilindja-ui` | Streamlit | 400 MB | Caddy (public) |
| `rilindja-api` | FastAPI, no model | 300 MB | `rilindja-ui` only (private `rilindja_internal` network) |

Each question makes one OpenRouter embedding call, one S3 Vectors query and one OpenRouter chat call. The API caps this with a per-client rate limit (`RATE_LIMIT_PER_MINUTE`, default 6) and a global daily cap (`DAILY_QUESTION_CAP`, default 60). `/health` makes no paid calls.

## 1. Read-only AWS credentials (one time, free)

Create an IAM user that can only query the one index. The server never gets the pipeline's write credentials.

```bash
aws iam create-user --user-name rilindja-query
aws iam put-user-policy --user-name rilindja-query --policy-name query-rilindja \
  --policy-document file://deploy/iam-query-policy.json
aws iam create-access-key --user-name rilindja-query   # copy the keys into the server .env
```

## 2. OpenRouter key

Create a separate key for the server and set a **credit limit** on it in the OpenRouter dashboard (e.g. $3). That is the hard ceiling on LLM spend.

## 3. Server files (`/opt/apps/rag-rl`)

```
/opt/apps/rag-rl/
  .env               # OPENROUTER_API_KEY, AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION=us-east-1,
                     # VECTOR_INDEX, PAGES_BUCKET (private bucket with the page scans, Phase 4b)
  data/fts.sqlite    # copied from the PC: scp data/fts.sqlite operavps:/opt/apps/rag-rl/data/
  src/               # git archive of main
  docker-compose.yml # copied from src/deploy/
```

The 1981 keyword index is about 180 MB; the full archive will be ~3.5 GB, so check `df -h` first. Copy it before `docker compose up`: the mount refuses to start without the file.

## 4. Build and start

```bash
ssh operavps
cd /opt/apps/rag-rl
rm -rf src && mkdir src && git -C /path/to/clone archive main | tar -x -C src   # or pipe git archive over ssh
docker build -t rilindja-api:live -f src/Dockerfile.api src
docker build -t rilindja-ui:live -f src/Dockerfile.ui src
cp src/deploy/docker-compose.yml docker-compose.yml
docker compose up -d
docker compose ps        # both healthy
free -m                  # RAM headroom
```

## 5. Caddy and DNS

Add a DNS A record for the subdomain, then add this to `caddy-infra/conf/Caddyfile` and reload Caddy:

```
rilindja.xhepi.dev {
    reverse_proxy rilindja-ui:8501
}
```

Streamlit uses a websocket; Caddy proxies it without extra config.
