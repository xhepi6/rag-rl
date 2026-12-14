# Deploying to a VPS

Nothing here runs automatically. Every step changes the server, AWS or DNS, so run each one by hand.

The live site runs on a shared 2 GB VPS behind [Caddy](https://caddyserver.com/). `deploy/first-deploy.sh` automates steps 1–4: set `DEPLOY_HOST` (an ssh host) and `PAGES_BUCKET`, and fill in the placeholders in `deploy/iam-query-policy.json` first.

## What runs

| Container | Image | RAM cap | Reachable from |
|---|---|---|---|
| `rilindja-web` | The site (`app/web.py`, `web/index.html`), API image | 120 MB | Caddy (public) |
| `rilindja-api` | FastAPI, no model | 300 MB | `rilindja-web` only (private `rilindja_internal` network) |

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
  data/fts.sqlite    # copied from the PC: scp data/fts.sqlite myvps:/opt/apps/rag-rl/data/
  src/               # git archive of main
  docker-compose.yml # copied from src/deploy/
```

The 1981 keyword index is about 180 MB; the full archive will be ~3.5 GB, so check `df -h` first. Copy it before `docker compose up`: the mount refuses to start without the file.

## 4. Build and start

```bash
ssh myvps
cd /opt/apps/rag-rl
rm -rf src && mkdir src && git -C /path/to/clone archive main | tar -x -C src   # or pipe git archive over ssh
docker build -t rilindja-api:live -f src/Dockerfile.api src
cp src/deploy/docker-compose.yml docker-compose.yml
docker compose up -d --remove-orphans
docker compose ps        # both up, the API healthy
free -m                  # RAM headroom
```

## 5. Caddy and DNS

Add a DNS A record for the subdomain, then add a site block to your Caddyfile and reload Caddy:

```
rilindja.example.com {
    reverse_proxy rilindja-web:8080
}
```

To run the same two containers locally, use the root `docker-compose.yml`.
