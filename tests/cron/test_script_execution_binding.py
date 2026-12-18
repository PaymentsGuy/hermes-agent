"""Execution identity belongs to the scheduled script child, not ambient env."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.cron.test_cron_script import cron_env  # existing isolated pytest fixture
from cron.execution_identity import current_cron_execution, enter_cron_execution, exit_cron_execution
from cron.scheduler_script import _run_job_script

__all__ = ['cron_env']  # pytest consumes this imported fixture by name

KEYS = ('_HERMES_CRON_EXECUTION_ID', '_HERMES_CRON_JOB_ID',
        '_HERMES_CRON_SOURCE', '_HERMES_CRON_PROFILE')


def make_execution_probe(home):
    path = home / 'scripts' / 'binding_execution_probe_path.py'
    path.write_text('import json, os\nprint(json.dumps({k:os.environ.get(k) for k in '+repr(KEYS)+"}))\n")
    return path


def run_bound(path, execution_id='execution-one', job_id='job-one', source='builtin'):
    token = enter_cron_execution({'id': job_id, 'name': 'Probe'}, execution_id,
                                 {'source':source,'scheduled_instant':'2026-12-18T15:00:00Z',
                                  'started_at':'2026-12-18T15:00:01Z'})
    try:
        ok, output = _run_job_script(str(path))
        assert ok, output
        return json.loads(output)
    finally:
        exit_cron_execution(token)


@pytest.mark.parametrize('source', ['builtin', 'direct'])
def test_script_receives_actual_scoped_identity(cron_env, source):
    execution_probe_path = make_execution_probe(cron_env)
    result = run_bound(execution_probe_path, source=source)
    assert result['_HERMES_CRON_EXECUTION_ID'] == 'execution-one'
    assert result['_HERMES_CRON_JOB_ID'] == 'job-one'
    assert result['_HERMES_CRON_SOURCE'] == source
    assert result['_HERMES_CRON_PROFILE'] == 'default'
    assert current_cron_execution() is None


@pytest.mark.parametrize('bound', [False, True])
def test_ambient_identity_cannot_leak_or_override(cron_env, monkeypatch, bound):
    execution_probe_path = make_execution_probe(cron_env)
    for key in KEYS:
        monkeypatch.setenv(key, 'stale-parent')
    monkeypatch.setenv('_HERMES_CRON_EXTERNAL_WORKER', 'stale-external-parent')
    if bound:
        result = run_bound(execution_probe_path)
        assert result['_HERMES_CRON_EXECUTION_ID'] == 'execution-one'
        assert result['_HERMES_CRON_JOB_ID'] == 'job-one'
    else:
        ok, output = _run_job_script(str(execution_probe_path))
        assert ok, output
        assert all(value is None for value in json.loads(output).values())
    assert all(os.environ[key] == 'stale-parent' for key in KEYS)
    assert os.environ['_HERMES_CRON_EXTERNAL_WORKER'] == 'stale-external-parent'


def test_delegated_child_cannot_claim_parent_execution(cron_env, monkeypatch):
    execution_probe_path = make_execution_probe(cron_env)
    from agent.delegation_context import delegated_child_context
    token = enter_cron_execution({'id':'parent-job'}, 'parent-execution', {'source':'builtin'})
    for key in KEYS:
        monkeypatch.setenv(key, 'ambient-parent')
    try:
        with delegated_child_context('fixture-child'):
            ok, output = _run_job_script(str(execution_probe_path))
            assert ok, output
            assert all(value is None for value in json.loads(output).values())
    finally:
        exit_cron_execution(token)


def test_parallel_jobs_have_distinct_child_identity(cron_env):
    execution_probe_path = make_execution_probe(cron_env)
    def run(index):
        return run_bound(execution_probe_path, execution_id=f'execution-{index}', job_id=f'job-{index}')
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, (1,2)))
    assert [r['_HERMES_CRON_EXECUTION_ID'] for r in results] == ['execution-1','execution-2']
    assert [r['_HERMES_CRON_JOB_ID'] for r in results] == ['job-1','job-2']
    assert current_cron_execution() is None
