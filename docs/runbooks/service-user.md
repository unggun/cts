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

## 7. Set up the deploy account

The deploy logs in as `cts` with an SSH key, and uses `sudo` only for the
restarts listed in `deploy/sudoers.d/cts-deploy`. If your workflow logs in as
root, only the fetch check (7c) applies.

### 7a. Install the sudo rules

Check first: set `RULES` to your copy of `deploy/sudoers.d/cts-deploy`, read it,
and compare it with the running traders. Each one needs its own line.

```bash
cat "$RULES"
systemctl list-units --plain --no-legend --state=running 'cts-paper-trader@*'
visudo -cf "$RULES"                                 # parsed OK; don't install it otherwise
```

Then install it, and check that every restart the deploy makes is allowed. This
only asks sudo; it restarts nothing.

```bash
install -o root -g root -m 440 "$RULES" /etc/sudoers.d/cts-deploy
visudo -c                                           # every file parsed OK
for unit in $(systemctl list-units --plain --no-legend --state=running 'cts-paper-trader@*' | awk '{print $1}') cts-downloader.timer; do
  runuser -u cts -- sudo -n -l /usr/bin/systemctl restart "$unit" || echo "NO RULE: $unit"
done                                                # one command per unit, no "NO RULE"
```

**When you add or remove a strategy, update this file and install it again.** The
deploy fails if a running trader has no rule. By then the code is already
updated and the other traders are restarted, but that trader keeps running the
old code until it is restarted.

The deploy restarts all traders at the same time, waits for them, and then checks
that each is active. If the SSH connection drops, the script still finishes on
the server, so check the traders before running a failed deploy again.

### 7b. Allow key-only login

Check first: the deploy key's public half is in the account's `authorized_keys`,
and you still have another way in as root.

```bash
CTS_HOME="$(getent passwd cts | cut -d: -f6)"
ssh-keygen -lf "$CTS_HOME/.ssh/authorized_keys"     # lists the deploy key's fingerprint
sshd -T -C user=cts,host=localhost,addr=127.0.0.1 | grep -i '^pubkeyauthentication'   # yes
```

Then set the password field to `*`. No password can match it, so the account can
log in with a key but never with a password. This replaces any existing password.

```bash
usermod -p '*' cts
runuser -u cts -- chmod 700 "$CTS_HOME/.ssh"
runuser -u cts -- chmod 600 "$CTS_HOME/.ssh/authorized_keys"
stat -c '%U:%G %a %n' "$CTS_HOME/.ssh" "$CTS_HOME/.ssh/authorized_keys"   # cts:cts 700 and cts:cts 600
getent shadow cts | cut -d: -f2                     # *
```

If you have the deploy key at hand, test it from another machine:
`ssh -i <key> -p <port> cts@<host> true` should print nothing and succeed. Don't
re-run an old deploy as a test, because it runs the old version of the workflow.

### 7c. Check the fetch

This changes nothing:

```bash
runuser -u cts -- env HOME="$(getent passwd cts | cut -d: -f6)" \
  git -C /opt/cts ls-remote https://github.com/unggun/cts.git refs/heads/main   # prints a commit
```

Merge only when 7a to 7c pass. After the merge, check that the workflow run is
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

This rolls back the bot only. To withdraw the deploy's sudo rules as well, run
`rm /etc/sudoers.d/cts-deploy`; the next deploy then stops at the first restart.

Leave the ownership as it is. Before installing the drop-in again, repeat steps
3 and 4.

## Keeping it working

Run git, pip and python in `/opt/cts` as `cts`, for example
`runuser -u cts -- git -C /opt/cts status`. Files another user creates there
make the next deploy stop at its ownership check; repeat step 4 to fix that.
