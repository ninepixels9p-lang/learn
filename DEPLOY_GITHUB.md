# Run the paper bot on GitHub and watch it from your phone

What you get: every NSE weekday GitHub starts the bot (fake money), it trades until the close, and a
**password-protected dashboard** is published to GitHub Pages. Open the link on your phone, type your password.

## One-time setup

1. **Create a public repository** on github.com (public = free Actions minutes and free Pages).
2. **Upload this folder** (install Git for Windows, then in the `trading_bot` folder):
   ```
   git init
   git add .
   git commit -m "paper bot"
   git branch -M main
   git remote add origin https://github.com/YOUR_NAME/YOUR_REPO.git
   git push -u origin main
   ```
   `.gitignore` keeps data, models and reports out of the repo. Check that `.github/workflows/paper_trading.yml` was uploaded.
3. **Pages:** repo Settings > Pages > Source = **GitHub Actions**.
4. **Secrets:** Settings > Secrets and variables > Actions > New repository secret. Create:
   - `DASHBOARD_PASSWORD`: what you type on your phone. Use a long passphrase (5+ random words).
   - `STATE_PASSWORD`: encrypts the saved data/model between runs. Long and random; keep a copy somewhere safe.
   - `DASHBOARD_SALT` (optional): 32 hex characters (`openssl rand -hex 16`). With it the phone's "remember me" keeps working between days.
5. **Test the pipeline on a weekend:** Actions > paper-trading > Run workflow. The bot sees no session and exits;
   the dashboard still builds. Open the page URL shown in the `deploy` job and check that your password works.
6. On the next weekday it starts by itself at 09:45 IST and finishes about 15:20 IST. Refresh the page after that.

## Keep in mind

- **The code is public** (that is the price of free). Never put keys, tokens or an Algo ID in `config.yaml` or any file.
- **Your results are not:** the bot's output goes to a file, saved state is encrypted, and the page is encrypted.
  The public Actions log shows only step names and exit codes. The last lines of the bot log appear inside the encrypted page.
- **Password strength is your protection.** Anyone can download the encrypted page and guess passwords offline, so weak passwords fail.
- **Holidays:** add NSE holiday dates to `session.holidays` in `config.yaml` (e.g. `["2026-12-25"]`). Otherwise the job sits idle all day.
- **Scheduled runs can start late** and GitHub may switch scheduled workflows off after about 60 days without repo activity.
  Look at the Actions tab now and then. (From general knowledge; check GitHub's docs.)
- **Yahoo data from GitHub's servers is untested.** If the dashboard shows many stale cycles, Yahoo is delayed or blocking.
- **Changed `STATE_PASSWORD`?** Restoring fails on purpose (so nothing is overwritten). Delete the `state` branch to start fresh.
- **Paper only.** This workflow never trades live; do not add broker keys to it.
