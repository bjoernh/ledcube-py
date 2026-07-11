"""``python -m ledcube`` — the app-authoring CLI (ledcube-py-spec §8.3).

Three verbs:

* ``new <name>``   — scaffold a new app: ``main.py``, ``README.md`` and a
  ``debian/`` skeleton from templates.
* ``emit``         — write ``manifest.toml`` + ``schema.toml`` for the app in the
  current directory, through cubekit's ``emit`` module (so a Python app's manifest
  is correct by the same construction as a Rust app's, §8.2).
* ``package``      — build the app's ``.deb`` with ``dpkg-deb`` over a staged tree:
  a two-line launcher at ``/usr/libexec/cube/apps/<name>`` (what cubed execs) and
  ``main.py`` + any sibling ``*.py`` modules next to it + ``manifest.toml`` +
  ``schema.toml`` under ``/usr/share/cube/apps/<name>/``. ``Depends: python3-ledcube``.

``emit`` and ``package`` load the app object by importing ``main.py`` (its
``if __name__ == "__main__"`` guard means the import never starts the loop).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


# ── templates ─────────────────────────────────────────────────────────────────

_MAIN_TEMPLATE = '''\
"""{name} — a Cube 2.0 app authored with ledcube (Python).

Draw with vectorized numpy over ``f.pixels`` (shape (64, 384, 3), uint8). A
per-pixel Python loop is ~100x over the Pi frame budget — compose whole frames.
Run ``python main.py`` for the dev window; ``python -m ledcube package`` to build
the installable ``.deb``.
"""

import numpy as np

import ledcube


class Params(ledcube.Params, schema_version=1):
    speed: float = ledcube.param(1.0, min=0.1, max=8.0)
    palette: str = ledcube.param("warm", choices=["warm", "cool", "mono"])


app = ledcube.App(
    name="{name}",
    display_name="{display_name}",
    version="0.1.0",
    category="animation",
    fps=30,
    params=Params,
    description="A Cube 2.0 app written in Python.",
    # requires=ledcube.Requires(inputs=["joystick"], sensors=["imu"]),
    # players=(1, 1),
)


@app.init
def init(ctx):
    # Return any object; it is threaded as the second arg into frame().
    return {{"t": 0.0}}


@app.frame
def frame(f, state):
    state["t"] += f.dt * f.params.speed
    ys = np.linspace(0.0, np.pi * 2, 64)[:, None]
    xs = np.linspace(0.0, np.pi * 2, 384)[None, :]
    v = (np.sin(xs + state["t"]) + np.sin(ys + state["t"])) * 0.5
    r = ((v + 1.0) * 127).astype(np.uint8)
    f.pixels[..., 0] = r
    f.pixels[..., 2] = 255 - r


if __name__ == "__main__":
    app.run()
'''

_README_TEMPLATE = """\
# {display_name}

A Cube 2.0 app authored with [ledcube](https://git.64b.de/LEDCube/ledcube-py)
(the Python SDK).

## Develop

```sh
pip install ledcube
python main.py                 # dev window (fallback backend)
CUBE_HOST=<cube> python main.py  # render on the real cube over LAN (remote backend)
```

## Package

```sh
python -m ledcube emit         # regenerate manifest.toml + schema.toml
python -m ledcube package      # build cube-app-{name}_<version>_all.deb
```

Install the resulting `.deb` on the cube; it `Depends: python3-ledcube` and is
launched by `cubed` like any other app.
"""

_DEBIAN_CHANGELOG = """\
cube-app-{name} ({version}) trixie; urgency=medium

  * Initial packaging.

 -- {maintainer}  {date}
"""

_DEBIAN_CONTROL = """\
Source: cube-app-{name}
Section: {section}
Priority: optional
Maintainer: {maintainer}
Build-Depends: debhelper-compat (= 13), python3, python3-ledcube
Standards-Version: 4.6.2

Package: cube-app-{name}
Architecture: all
Depends: ${{misc:Depends}}, python3 (>= 3.11), python3-ledcube
Description: {display_name} — a Cube 2.0 app (Python)
 A Cube 2.0 app authored with ledcube, the Python SDK. Built and installed via
 `python -m ledcube package` (dpkg-deb over a staged tree); cubed launches it
 from /usr/libexec/cube/apps/{name}.
"""

_DEBIAN_COPYRIGHT = """\
Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/
Upstream-Name: cube-app-{name}

Files: *
Copyright: {year} {maintainer}
License: MIT
"""

_DEBIAN_README = """\
This debian/ skeleton documents the package metadata. The supported build path
is `python -m ledcube package`, which stages the launcher + main.py + emitted
manifest/schema and calls dpkg-deb directly — no dpkg-buildpackage needed for a
pure-script app deb (ledcube-py-spec §8.2).
"""

_LAUNCHER_TEMPLATE = """\
#!/bin/sh
exec /usr/bin/python3 /usr/share/cube/apps/{name}/main.py
"""


# ── app loading ────────────────────────────────────────────────────────────────


def _find_app(mod, path: Path):
    """Return the ledcube.App instance defined in an imported main module."""
    import ledcube

    cand = getattr(mod, "app", None)
    if isinstance(cand, ledcube.App):
        return cand
    apps = [v for v in vars(mod).values() if isinstance(v, ledcube.App)]
    if len(apps) == 1:
        return apps[0]
    if not apps:
        raise SystemExit(f"{path}: no ledcube.App instance found (expected `app = ledcube.App(...)`)")
    raise SystemExit(f"{path}: multiple ledcube.App instances found; name one `app`")


def _load_app(path: Path):
    """Import ``main.py`` and return its ledcube.App (the __main__ guard means the
    import never calls app.run())."""
    path = path.resolve()
    if not path.is_file():
        raise SystemExit(f"no such app file: {path}")
    # Let the module import its own sibling modules / assets.
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_ledcube_app_main", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return _find_app(mod, path)


# ── new ─────────────────────────────────────────────────────────────────────────


def _cmd_new(args) -> int:
    name = args.name
    if not _NAME_RE.match(name):
        raise SystemExit(
            f"invalid app name {name!r}: use lowercase letters, digits and "
            f"underscores, starting with a letter (it is the manifest [app] name)"
        )
    dest = Path(args.dir) if args.dir else Path(name)
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest}/ already exists and is not empty")
    display_name = args.display_name or name.replace("_", " ").title()
    maintainer = _maintainer()
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)

    (dest / "debian").mkdir(parents=True, exist_ok=True)
    _write(dest / "main.py", _MAIN_TEMPLATE.format(name=name, display_name=display_name))
    _write(dest / "README.md", _README_TEMPLATE.format(name=name, display_name=display_name))
    _write(
        dest / "debian" / "changelog",
        _DEBIAN_CHANGELOG.format(
            name=name, version="0.1.0", maintainer=maintainer,
            date=now.strftime("%a, %d %b %Y %H:%M:%S +0000"),
        ),
    )
    _write(
        dest / "debian" / "control",
        _DEBIAN_CONTROL.format(
            name=name, display_name=display_name, maintainer=maintainer,
            section="games",
        ),
    )
    _write(
        dest / "debian" / "copyright",
        _DEBIAN_COPYRIGHT.format(name=name, maintainer=maintainer, year=now.year),
    )
    _write(dest / "debian" / "README.packaging", _DEBIAN_README)

    print(f"scaffolded {dest}/")
    for p in ("main.py", "README.md", "debian/control", "debian/changelog"):
        print(f"  {dest}/{p}")
    print(f"\nnext:\n  cd {dest} && python main.py        # dev window")
    print("  python -m ledcube package          # build the .deb")
    return 0


# ── emit ─────────────────────────────────────────────────────────────────────────


def _cmd_emit(args) -> int:
    app = _load_app(Path(args.app))
    out = Path(args.out) if args.out else Path(args.app).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.toml"
    schema = out / "schema.toml"
    manifest.write_text(app.emit_manifest())
    schema.write_text(app.emit_schema())
    print(f"wrote {manifest}")
    print(f"wrote {schema}")
    return 0


# ── package ──────────────────────────────────────────────────────────────────────


def _cmd_package(args) -> int:
    if shutil.which("dpkg-deb") is None:
        raise SystemExit("dpkg-deb not found — install dpkg-dev to build app debs")
    app_path = Path(args.app).resolve()
    app = _load_app(app_path)
    name = app.name
    if not _NAME_RE.match(name):
        raise SystemExit(f"app name {name!r} is not a valid manifest id (dash-free lowercase)")
    version = app.version
    pkg = f"cube-app-{name}"
    section = "games" if app.category == "game" else "misc"
    maintainer = _maintainer()

    outdir = Path(args.out) if args.out else Path.cwd()
    outdir.mkdir(parents=True, exist_ok=True)
    deb = outdir / f"{pkg}_{version}_all.deb"

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "stage"
        # Layout the app expects on the cube (verified against a Rust app deb).
        bindir = root / "usr/libexec/cube/apps"
        metadir = root / "usr/share/cube/apps" / name
        docdir = root / "usr/share/doc" / pkg
        debiandir = root / "DEBIAN"
        for d in (bindir, metadir, docdir, debiandir):
            d.mkdir(parents=True, exist_ok=True)

        # Launcher (what cube-app@<name>.service execs) — 0755.
        launcher = bindir / name
        launcher.write_text(_LAUNCHER_TEMPLATE.format(name=name))
        launcher.chmod(0o755)

        # main.py + emitted metadata under the app's share dir. Also stage every
        # sibling module in the app's directory (flat *.py files next to main.py,
        # e.g. a `geometry.py` / `physics.py` split) — _load_app() already puts
        # that directory on sys.path so the app can import them, so the deb must
        # carry them too or the shipped app ImportErrors at launch.
        shutil.copyfile(app_path, metadir / "main.py")
        for sibling in sorted(app_path.parent.glob("*.py")):
            if sibling == app_path:
                continue
            shutil.copyfile(sibling, metadir / sibling.name)
        (metadir / "manifest.toml").write_text(app.emit_manifest())
        (metadir / "schema.toml").write_text(app.emit_schema())

        (docdir / "copyright").write_text(
            _DEBIAN_COPYRIGHT.format(name=name, maintainer=maintainer, year=_year())
        )

        installed_kb = _installed_size_kb(root)
        (debiandir / "control").write_text(
            _pkg_control(
                pkg=pkg, version=version, section=section, maintainer=maintainer,
                display_name=app.display_name, description=app._description,
                installed_kb=installed_kb,
            )
        )

        # Normalize perms so the deb is umask-independent and lintian-clean: dirs
        # 0755, files 0644, except the launcher which stays executable.
        for p in root.rglob("*"):
            if p.is_dir():
                p.chmod(0o755)
            elif p != launcher:
                p.chmod(0o644)
        launcher.chmod(0o755)

        subprocess.run(
            ["dpkg-deb", "--root-owner-group", "--build", str(root), str(deb)],
            check=True,
        )

    print(f"built {deb}")
    return 0


def _pkg_control(*, pkg, version, section, maintainer, display_name, description, installed_kb) -> str:
    desc = description or f"{display_name} — a Cube 2.0 app authored with ledcube (Python)."
    # Fold the one-line synopsis + a wrapped extended description.
    return (
        f"Package: {pkg}\n"
        f"Version: {version}\n"
        f"Architecture: all\n"
        f"Maintainer: {maintainer}\n"
        f"Installed-Size: {installed_kb}\n"
        f"Depends: python3 (>= 3.11), python3-ledcube\n"
        f"Section: {section}\n"
        f"Priority: optional\n"
        f"Description: {display_name} — a Cube 2.0 app (Python)\n"
        f" {desc}\n"
    )


# ── helpers ──────────────────────────────────────────────────────────────────────


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def _maintainer() -> str:
    name = os.environ.get("DEBFULLNAME") or os.environ.get("USER") or "Cube App Author"
    email = os.environ.get("DEBEMAIL") or f"{os.environ.get('USER', 'author')}@localhost"
    return f"{name} <{email}>"


def _year() -> int:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).year


def _installed_size_kb(root: Path) -> int:
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    # Debian's Installed-Size is an estimate in KiB, rounded up.
    return max(1, (total + 1023) // 1024)


# ── entrypoint ───────────────────────────────────────────────────────────────────


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ledcube",
        description="Author, emit metadata for, and package Cube 2.0 Python apps.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_new = sub.add_parser("new", help="scaffold a new app")
    p_new.add_argument("name", help="app id (dash-free lowercase; the manifest [app] name)")
    p_new.add_argument("--dir", help="target directory (default: ./<name>)")
    p_new.add_argument("--display-name", dest="display_name", help="human-readable name")
    p_new.set_defaults(func=_cmd_new)

    p_emit = sub.add_parser("emit", help="write manifest.toml + schema.toml")
    p_emit.add_argument("--app", default="main.py", help="app file (default: ./main.py)")
    p_emit.add_argument("--out", help="output directory (default: alongside the app)")
    p_emit.set_defaults(func=_cmd_emit)

    p_pkg = sub.add_parser("package", help="build the app .deb")
    p_pkg.add_argument("--app", default="main.py", help="app file (default: ./main.py)")
    p_pkg.add_argument("--out", help="output directory (default: cwd)")
    p_pkg.set_defaults(func=_cmd_package)

    args = parser.parse_args(argv)
    return args.func(args)
