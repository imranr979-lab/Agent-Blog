# Deployment
- **Render:** `render.yaml` blueprint. Set `ANTHROPIC_API_KEY`, `TAVILY_API_KEY`, `GOOGLE_API_KEY`, `BLOG_API_KEY` in the dashboard.
- **AWS:** `infra/terraform/aws`: `terraform init && terraform plan -var github_repo=OWNER/REPO -var image=... -var certificate_arn=... -var alarm_email=...`. Set secret values with `aws secretsmanager put-secret-value`. `/metrics` is blocked on the public listener.
- **Local:** `docker compose up --build`.

Status: written and syntax-checked only; not applied to a real account.
