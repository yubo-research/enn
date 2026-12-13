from __future__ import annotations

import os

from evals.harness import work_dirs


def test_forked_child_exit_keeps_the_shared_root():
    pid = os.fork()
    if pid == 0:
        work_dirs._remove_root_in_owner()
        os._exit(0)
    os.waitpid(pid, 0)
    assert os.path.isdir(work_dirs._ROOT)
    assert os.path.isdir(work_dirs.fresh_work_dir())
