"""Shared writer for the one numbers file (config.NUMBERS_FILE).

Each analysis script owns one top-level section and replaces it wholesale on every run, so
a number can only ever come from the script named in its section, together with the one
input file recorded next to it.
"""
import datetime
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


def _git_commit():
    try:
        out = subprocess.run(['git', '-C', str(config.REPO_ROOT), 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(config.REPO_ROOT), 'status', '--porcelain'],
                               capture_output=True, text=True, check=True).stdout.strip()
        return out + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def write_section(section, script, input_file, values):
    """Replace `section` in the numbers file, keeping every other section untouched."""
    path = Path(config.NUMBERS_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[section] = {
        'script': str(Path(script).resolve().relative_to(config.REPO_ROOT)),
        'input': ({k: str(v) for k, v in input_file.items()} if isinstance(input_file, dict)
                  else str(input_file)),
        'repo_commit': _git_commit(),
        'written': datetime.datetime.now().isoformat(timespec='seconds'),
        'values': values,
    }
    path.write_text(json.dumps(data, indent=2, sort_keys=False,
                               default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
    return path
