"""Deploy workflow and systemd drop-in: static checks, plus runs of the deploy
script against stub commands (nothing real is fetched, installed or restarted)."""
import configparser
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
WORKFLOW = ROOT / ".github/workflows/deploy.yml"
DROPIN = ROOT / "deploy/systemd/cts-telegram-bot.service.d/service-user.conf"
SUDOERS = ROOT / "deploy/sudoers.d/cts-deploy"

# Each stub logs "<effective user> <command> <args>". sudo and runuser switch
# FAKE_USER and run the rest, so the log shows who really ran each command.
STUBS = {
    "log": 'echo "$FAKE_USER $*" >> "$LOG"',
    "id": 'case "$1" in -un) echo "$FAKE_USER";; -u) [ "$FAKE_USER" = root ] && echo 0 || echo 1000;; esac',
    "getent": "echo cts:x:1:1::/home/cts:/bin/bash",
    "sudo": 'u=root; [ "$1" = -n ] && shift; [ "$1" = -u ] && { u=$2; shift 2; }; '
            '[ "$1" = -- ] && shift; FAKE_USER=$u exec "$@"',
    "runuser": '[ "$FAKE_USER" = root ] || exit 1; u=$2; shift 3; FAKE_USER=$u exec "$@"',
    "find": 'log find; printf "%s" "$NOT_OWNED"',
    "git": 'log git "$1"; [ "$FAIL" != "git-$1" ]',
    "pip": 'log pip; [ "$FAIL" != pip ]',
    "python": 'log python; [ "$FAIL" != python ]',
    "systemctl": 'case "$1" in '
                 'list-units) [ "$FAIL" = list-units ] && exit 1; '
                 'printf "cts-paper-trader@%s.service loaded active running x\\n" cvd macd;; '
                 'is-active) [ "$TIMER_ACTIVE" = 1 ];; '
                 '*) log systemctl "$@"; [ "$FAIL" != "$1" ];; esac',
}


def deploy_script() -> str:
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["deploy"]["steps"]
    return next(s for s in steps if "ssh-action" in s["uses"])["with"]["script"]


@pytest.fixture
def run(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("needs bash")
    app, stubs, log = tmp_path / "app", tmp_path / "stubs", tmp_path / "log"
    (app / "venv/bin").mkdir(parents=True)
    stubs.mkdir()
    for name, body in STUBS.items():
        folder = app / "venv/bin" if name in ("pip", "python") else stubs
        (folder / name).write_text(f"#!/bin/bash\n{body}\n")
        (folder / name).chmod(0o755)
    script = deploy_script()
    assert "APP_DIR=/opt/cts\n" in script
    script = script.replace("APP_DIR=/opt/cts\n", f"APP_DIR={app}\n")
    assert "/opt/cts" not in script  # nothing can reach a real install

    def _run(user, fail="", not_owned="", timer_active="1"):
        log.write_text("")
        env = {"PATH": f"{stubs}:{os.environ['PATH']}", "LOG": str(log), "FAKE_USER": user,
               "FAIL": fail, "NOT_OWNED": not_owned, "TIMER_ACTIVE": timer_active}
        result = subprocess.run(["bash", "-c", script], env=env, capture_output=True,
                                text=True, timeout=30)
        return result, log.read_text().splitlines()

    return _run


SUCCESS = [
    "cts find", "cts git fetch", "cts git reset", "cts pip", "cts python",
    "root systemctl restart cts-paper-trader@cvd.service",
    "root systemctl restart cts-paper-trader@macd.service",
    "root systemctl restart cts-downloader.timer",
]


def test_script_parses():
    subprocess.run(["bash", "-n"], input=deploy_script(), text=True, check=True)


@pytest.mark.parametrize("user", ["root", "cts", "deployer"])
def test_only_restarts_are_privileged(run, user):
    result, calls = run(user)
    assert result.returncode == 0, result.stderr
    assert calls == SUCCESS
    assert "Deploy complete" in result.stdout


@pytest.mark.parametrize("fail,done", [
    ("git-fetch", 2), ("git-reset", 3), ("pip", 4), ("python", 5), ("list-units", 5), ("restart", 6),
])
def test_stops_on_first_error(run, fail, done):
    result, calls = run("deployer", fail=fail)
    assert result.returncode != 0
    assert calls == SUCCESS[:done]
    assert "Deploy complete" not in result.stdout


def test_stops_before_changes_when_ownership_is_wrong(run):
    result, calls = run("root", not_owned="/some/private/path")
    assert result.returncode != 0
    assert calls == SUCCESS[:1]
    assert "/some/private/path" not in result.stdout + result.stderr  # the log is public


def test_inactive_downloader_timer_is_not_started(run):
    result, calls = run("root", timer_active="0")
    assert result.returncode == 0
    assert calls == SUCCESS[:-1]


def test_script_never_touches_learning_units_or_enables_anything():
    script = deploy_script()
    assert "cts-learning" not in script
    for verb in ("enable", "start"):
        assert f"systemctl {verb}" not in script


def test_dropin_settings():
    parser = configparser.ConfigParser(strict=True, interpolation=None)
    parser.optionxform = str
    parser.read(DROPIN)
    service = dict(parser["Service"])
    expected = {"User": "cts", "Group": "cts", "NoNewPrivileges": "yes", "PrivateTmp": "yes",
                "ProtectSystem": "strict", "ReadWritePaths": "/opt/cts/data",
                "ProtectHome": "tmpfs"}  # "yes" makes git log "Permission denied" at startup
    assert {k: service.get(k) for k in expected} == expected


def sudo_rules() -> list:
    return [l for l in SUDOERS.read_text().splitlines() if l.strip() and not l.startswith("#")]


def test_sudoers_file_is_accepted_by_visudo():
    visudo = shutil.which("visudo", path=os.environ.get("PATH", "") + ":/usr/sbin:/sbin")
    if not visudo:
        pytest.skip("needs visudo")
    result = subprocess.run([visudo, "-cf", str(SUDOERS)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_sudoers_allows_only_exact_restarts():
    rule = re.compile(r"cts ALL=\(root\) NOPASSWD: /usr/bin/systemctl restart "
                      r"(cts-paper-trader@[a-z0-9_]+\.service|cts-downloader\.timer)")
    rules = sudo_rules()
    assert rules and len(set(rules)) == len(rules)
    for line in rules:
        assert rule.fullmatch(line), line  # also rules out wildcards and learning units


def test_sudoers_covers_the_restarts_the_script_makes(run):
    _, calls = run("cts")
    restarts = [c.removeprefix("root ") for c in calls if c.startswith("root ")]
    allowed = {line.split("/usr/bin/", 1)[1] for line in sudo_rules()}
    assert restarts and set(restarts) <= allowed
