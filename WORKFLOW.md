# Easy Daily Workflow

**Team:** Amit Cohen · Adi Vaknin · Eyal Matityahu

## Run the app (every time)

### First time only
1. Double-click **`setup.bat`**
2. Wait until it says "Done!"

### Every time after that
1. Double-click **`run.bat`**
2. Your browser opens with the app
3. To stop: close the black window, or press `Ctrl + C` inside it

---

## Save your work to GitHub (good team habit)

Use **GitHub Desktop** — do not type `git` in PowerShell.

### Every time you finish working

1. Open **GitHub Desktop**
2. Make sure the repo is:
   `C:\Users\23eya\rl-escape-room`
3. You will see changed files on the left
4. Bottom left: write a short message, for example:
   - `Fix Room 2 training graph`
   - `Update README`
   - `Improve Room 5 obstacles`
5. Click **Commit to main**
6. Click **Push origin** (top)

Now your teammates can see the changes on GitHub.

### Before you start working (if teammates also edit code)

1. Open **GitHub Desktop**
2. Click **Fetch origin**
3. If there are updates, click **Pull origin**
4. Then work on the code

---

## Good commit message examples

| Bad | Good |
|-----|------|
| `update` | `Fix Streamlit slider duplicate keys` |
| `changes` | `Add trap cells to Room 2 map` |
| `aaa` | `Tune SARSA hyperparameters for Room 2` |

Write **what changed** and **why** in a few words.

---

## Team rules (recommended)

1. **Pull before you work**
2. **Push when you finish**
3. Don't all edit the same file at the same time
4. One person per room/task when possible
5. Keep `README.md` updated with final hyperparameters

---

## GitHub repo

https://github.com/EyalMatityahu/rl-escape-room
