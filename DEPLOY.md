# Money Wiser — deploy from GitHub or Render

## One-time setup
1. Put these files in your GitHub repository (keep the folders):
   - `server.py`, `bundle.py`, `requirements.txt`, `render.yaml`
   - `scripts/check.py`
   - `.github/workflows/deploy.yml`
2. In Render: **New** → **Blueprint** → choose the repository → **Apply**. Render reads `render.yaml`, creates the service `money-wiser`, and asks you for the secret values (GROQ_API_KEY, DATA_ENCRYPTION_KEY, GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, SMTP_USER, SMTP_PASSWORD, and others marked "sync false").
   - If the service already exists, open it and keep its environment values; the blueprint updates the settings.
3. Optional, for one-tap deploys from GitHub: in Render open the service → **Settings** → **Deploy Hook** → copy it. In GitHub → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**, name `RENDER_DEPLOY_HOOK`, paste the hook.

## Day-to-day
- **From GitHub:** commit a change to `main`. The check runs (code compiles, bundle checksums match, scripts parse). If it passes, Render deploys (automatically, or through the deploy hook).
- **From Render:** **Manual Deploy** → **Deploy latest commit** works at any time.

## Check that it is live
- `https://YOUR-SERVICE.onrender.com/api/health` should show the version and `"intact": true`.
- `/api/ping` should show `{"ok": true}`.

## Rules to keep it working
- Never edit `bundle.py` by hand. Rebuild it when web files change, then commit.
- Keep secrets only in Render (or GitHub secrets). Never commit keys.
