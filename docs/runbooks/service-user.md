# Runbook: run the services as a dedicated user

The Telegram bot runs as `cts`, with write access only to `/opt/cts/data`. The
deploy workflow runs git, pip and python as `cts`, and uses privileges only to
restart services.

Do the steps in order, in one root shell, **before** merging a change to
`.github/workflows/deploy.yml`: a merge to `main` starts a deploy, and the deploy
stops at its ownership check if step 4 hasn't been done. Nothing here starts or
enables the learning timers.

If a check doesn't give the expected result, stop there.

## 1. Check the starting point

```bash
id cts                                              # the user exists
systemctl is-active cts-telegram-bot                # active
systemctl cat cts-telegram-bot                      # note the current settings
stat -c '%U:%G %a %n' /opt/cts/config.yaml          # expect cts:cts 600
git -c safe.directory=/opt/cts -C /opt/cts status --short   # empty, or only ?? lines (see below)
find /opt/cts -xdev -type f -links +1               # expect no output (no hard links)
```

`git status` may print nothing. Lines starting with `??` are untracked files and
are fine. Any other line is a changed tracked file, which a deploy would discard.

## 2. Install the drop-in

Check first: read the file, and make sure it is the reviewed version. Set `SRC`
to your copy of `deploy/systemd/cts-telegram-bot.service.d/service-user.conf`.

```bash
cat "$SRC"
install -D -o root -g root -m 644 "$SRC" \
  /etc/systemd/system/cts-telegram-bot.service.d/service-user.conf
systemctl daemon-reload
systemd-analyze verify /etc/systemd/system/cts-telegram-bot.service   # no errors about this unit
systemctl show cts-telegram-bot -p User -p Group -p ReadWritePaths -p ProtectHome   # cts, cts, /opt/cts/data, tmpfs
```

The running bot is unaffected until it restarts.

## 3. Stop the bot

Check first: step 2 showed `User=cts`. Stopping the bot keeps it from writing
files while ownership changes. The paper traders can keep running.

```bash
systemctl stop cts-telegram-bot
systemctl is-active cts-telegram-bot                # inactive
```

## 4. Fix ownership

Check first: list what will change. Everything listed should be inside `/opt/cts`.

```bash
find -P /opt/cts -xdev -path /opt/cts/.git/worktrees -prune -o \
  \( ! -user cts -o ! -group cts \) -print | less
```

Then change it. `-P` and `chown -h` mean links are never followed, and file
modes don't change. `.git/worktrees` is left out because each entry belongs to
whoever created that worktree.

```bash
find -P /opt/cts -xdev -path /opt/cts/.git/worktrees -prune -o \
  \( ! -user cts -o ! -group cts \) -execdir chown -h cts:cts {} +
```

Check after:

```bash
find -P /opt/cts -xdev -path /opt/cts/.git/worktrees -prune -o \
  \( ! -user cts -o ! -group cts \) -print | wc -l  # 0
stat -c '%U:%G %a %n' /opt/cts/config.yaml          # still cts:cts 600
```

## 5. Start the bot

Check first: the count in step 4 is 0.

```bash
date '+%F %T' | tee /root/cts-bot-start.txt         # used by the 24-hour check
systemctl start cts-telegram-bot
sleep 15
systemctl is-active cts-telegram-bot                # active
ps -o user=,args= -p "$(systemctl show -p MainPID --value cts-telegram-bot)"   # user is cts
journalctl -u cts-telegram-bot --since "$(cat /root/cts-bot-start.txt)" --no-pager  # "started. Listening for commands..."
```

The log should have no "Permission denied" lines.

## 6. Check the commands

In Telegram, send `/help`, `/positions`, `/equity`, `/readiness`,
`/readiness cvd`, `/journal` and `/journal cvd`. Each should answer normally.
Read the `/readiness` reply: it shows a failure as "error" for a strategy and
doesn't log it.

## 7. Check what the deploy needs

Set `DEPLOY_USER` to the login name the workflow uses. Skip this if it is root.

```bash
sudo -u "$DEPLOY_USER" sudo -n -l systemctl restart cts-paper-trader@cvd.service
sudo -u "$DEPLOY_USER" sudo -n -l systemctl restart cts-downloader.timer
# Only if DEPLOY_USER is not cts:
sudo -u "$DEPLOY_USER" sudo -n -u cts -- env true
```

Each `-l` command should print the command back; the last should print nothing.
Then check that `cts` can fetch. This changes nothing:

```bash
runuser -u cts -- env HOME="$(getent passwd cts | cut -d: -f6)" \
  git -C /opt/cts ls-remote https://github.com/unggun/cts.git refs/heads/main
```

Merge only when these pass. After the merge, check that the workflow run is
green and `systemctl list-units 'cts-paper-trader@*'` shows the same traders
running. The deploy doesn't restart the bot, so restart it by hand when a change
touches bot code.

## 8. Check again after 24 hours

```bash
systemctl show cts-telegram-bot -p ActiveState -p NRestarts -p User   # active, 0, cts
ps -o user=,etime= -p "$(systemctl show -p MainPID --value cts-telegram-bot)"   # cts, over 1 day
journalctl -u cts-telegram-bot --since "$(cat /root/cts-bot-start.txt)" --no-pager \
  | grep -iE 'permission denied|not permitted|read-only|readonly|unable to open|command error|traceback'
```

The `grep` should print nothing. Send the commands from step 6 once more.

## Update an installed drop-in

Repeat step 2 with the new file, then restart the bot and restart the 24-hour
clock:

```bash
date '+%F %T' | tee /root/cts-bot-start.txt
systemctl restart cts-telegram-bot
```

Then do the checks in steps 5, 6 and 8. Ownership doesn't need fixing again.

## Roll back

Check first: `systemctl cat cts-telegram-bot` lists `service-user.conf`.

```bash
rm /etc/systemd/system/cts-telegram-bot.service.d/service-user.conf
systemctl daemon-reload
systemctl restart cts-telegram-bot
systemctl is-active cts-telegram-bot                # active
systemctl show cts-telegram-bot -p User             # the setting noted in step 1
```

Leave the ownership as it is. Before installing the drop-in again, repeat steps
3 and 4.

## Keeping it working

Run git, pip and python in `/opt/cts` as `cts`, for example
`runuser -u cts -- git -C /opt/cts status`. Files another user creates there
make the next deploy stop at its ownership check; repeat step 4 to fix that.
