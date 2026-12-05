"""What the environment pool asks of its simulator processes (CPU, against a stand-in server)."""

import pathlib
import sys

import pytest

from flashrt_train.rl.envs.libero.pool import EnvPool

STUB = str(pathlib.Path(__file__).with_name("stub_env_server.py"))


def test_a_simulator_error_is_raised_with_its_reason_and_environment(tmp_path):
    for task, reason in (("broken", "environment 3: ValueError: no such task"), ("gone", "environment 3: its simulator ended without a reply")):
        pool = EnvPool(2, sys.executable, tmp_path, server=STUB, first=2)
        try:
            with pytest.raises(RuntimeError, match=reason):
                pool.make("suite", task, ids=[1])
        finally:
            pool.close()


def test_the_server_reports_what_stopped_it(tmp_path):
    """The real server, here without a task it can make (or without its simulator): the reason arrives, not a closed pipe."""
    pool = EnvPool(1, sys.executable, tmp_path)
    try:
        with pytest.raises(RuntimeError, match="environment 0: [A-Za-z]+Error"):
            pool.make("no_such_suite", "no_such_task")
    finally:
        pool.close()
