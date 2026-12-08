"""Build the optional scheduler extension next to the Python package on Linux."""

import os
from pathlib import Path
import shlex
import subprocess
import sysconfig

import torch


def main():
    root = Path(__file__).resolve().parents[1]
    pybind = Path(torch.__file__).resolve().parent / 'include'
    target = root / 'nanovllm' / ('_scheduler_native' + sysconfig.get_config_var('EXT_SUFFIX'))
    cmd = shlex.split(os.environ.get('CXX', 'c++'))
    cmd += ['-std=c++20', '-O3', '-shared', '-fPIC', '-fvisibility=hidden',
            '-I', sysconfig.get_path('include'), '-I', str(pybind),
            str(root / 'csrc/pybind_scheduler.cpp'), '-o', str(target)]
    subprocess.run(cmd, check=True)
    print(target)


if __name__ == '__main__':
    main()
