"""CLI tests (ledcube-py-spec §8.3): ``new`` scaffolds the expected tree,
``emit`` produces TOML that parses and matches cubed's expected manifest/schema
fields, and ``package`` builds a ``.deb`` carrying the three key install paths.

The metadata assertions pin the same fields a Rust app deb ships (verified against
cube-app-tron3d): ``[app]`` name/category, ``[requires]`` inputs + the cubekit SDK
requirement, and the per-param schema tables.
"""

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

import ledcube
from ledcube import cli

ROOT = Path(__file__).resolve().parent.parent
PYSNAKE = ROOT / "examples" / "packaged" / "pysnake" / "main.py"


# ── new ──────────────────────────────────────────────────────────────────────


def test_new_scaffolds_expected_files(tmp_path):
    dest = tmp_path / "coolapp"
    assert cli.main(["new", "coolapp", "--dir", str(dest)]) == 0

    for rel in ("main.py", "README.md", "debian/control", "debian/changelog", "debian/copyright"):
        assert (dest / rel).is_file(), f"missing {rel}"

    # The scaffolded main.py loads as a real app with the given id.
    app = cli._load_app(dest / "main.py")
    assert isinstance(app, ledcube.App)
    assert app.name == "coolapp"

    control = (dest / "debian" / "control").read_text()
    assert "Package: cube-app-coolapp" in control
    assert "python3-ledcube" in control


def test_new_rejects_bad_name(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["new", "Bad-Name", "--dir", str(tmp_path / "x")])


# ── emit ─────────────────────────────────────────────────────────────────────


def test_emit_writes_parseable_toml_matching_fields(tmp_path):
    out = tmp_path / "emitted"
    assert cli.main(["emit", "--app", str(PYSNAKE), "--out", str(out)]) == 0

    manifest = tomllib.loads((out / "manifest.toml").read_text())
    assert manifest["app"]["name"] == "pysnake"
    assert manifest["app"]["display_name"] == "Snake (Python)"
    assert manifest["app"]["category"] == "game"
    assert manifest["app"]["players"] == {"min": 1, "max": 1}
    assert manifest["requires"]["inputs"] == ["joystick"]
    assert manifest["requires"]["sensors"] == []
    # cubekit fills its own SDK requirement — the manifest is a cubekit app.
    assert "cubekit" in manifest["requires"]

    schema = tomllib.loads((out / "schema.toml").read_text())
    assert schema["schema_version"] == 1
    speed = schema["params"]["speed"]
    assert speed["type"] == "float"
    assert speed["min"] == 1.0 and speed["max"] == 30.0


def test_emit_manifest_loads_all_categories():
    # Each category maps to a manifest category the loader accepts.
    for cat in ("animation", "game", "info"):
        app = ledcube.App(name="probe", category=cat, fps=30)

        @app.frame
        def _f(f):
            pass

        manifest = tomllib.loads(app.emit_manifest())
        assert manifest["app"]["category"] in ("visualizer", "game", "utility")


# ── package ──────────────────────────────────────────────────────────────────

needs_dpkg = pytest.mark.skipif(
    shutil.which("dpkg-deb") is None, reason="dpkg-deb not installed"
)


@needs_dpkg
def test_package_builds_deb_with_key_paths(tmp_path):
    assert cli.main(["package", "--app", str(PYSNAKE), "--out", str(tmp_path)]) == 0
    deb = tmp_path / "cube-app-pysnake_0.1.0_all.deb"
    assert deb.is_file()

    contents = subprocess.run(
        ["dpkg-deb", "-c", str(deb)], capture_output=True, text=True, check=True
    ).stdout
    for path in (
        "./usr/libexec/cube/apps/pysnake",
        "./usr/share/cube/apps/pysnake/main.py",
        "./usr/share/cube/apps/pysnake/manifest.toml",
        "./usr/share/cube/apps/pysnake/schema.toml",
    ):
        assert path in contents, f"{path} missing from deb\n{contents}"
    # The launcher is executable.
    assert "-rwxr-xr-x" in contents.split("apps/pysnake\n")[0].splitlines()[-1]

    info = subprocess.run(
        ["dpkg-deb", "-I", str(deb)], capture_output=True, text=True, check=True
    ).stdout
    assert "Package: cube-app-pysnake" in info
    assert "Architecture: all" in info
    assert "python3-ledcube" in info


@needs_dpkg
def test_package_launcher_execs_python_main(tmp_path):
    cli.main(["package", "--app", str(PYSNAKE), "--out", str(tmp_path)])
    deb = tmp_path / "cube-app-pysnake_0.1.0_all.deb"
    extract = tmp_path / "x"
    extract.mkdir()
    subprocess.run(["dpkg-deb", "-x", str(deb), str(extract)], check=True)
    launcher = (extract / "usr/libexec/cube/apps/pysnake").read_text()
    assert launcher.splitlines()[0] == "#!/bin/sh"
    assert "/usr/bin/python3 /usr/share/cube/apps/pysnake/main.py" in launcher


@needs_dpkg
def test_package_stages_sibling_modules(tmp_path):
    """A multi-file app (main.py + sibling *.py modules it imports) must ship
    every sibling module in the deb — _load_app() puts the app's directory on
    sys.path precisely so main.py can `import helper`, so the packaged app must
    carry `helper.py` too or it ImportErrors at launch on the cube."""
    appdir = tmp_path / "multiapp"
    appdir.mkdir()
    (appdir / "helper.py").write_text("GREETING = 'hi'\n")
    (appdir / "other.py").write_text("VALUE = 42\n")
    (appdir / "main.py").write_text(
        "import ledcube\n"
        "from helper import GREETING\n"
        "from other import VALUE\n"
        "\n"
        "app = ledcube.App(name='multiapp', category='game', fps=30)\n"
        "\n"
        "@app.frame\n"
        "def _f(f):\n"
        "    pass\n"
    )

    out = tmp_path / "out"
    assert cli.main(["package", "--app", str(appdir / "main.py"), "--out", str(out)]) == 0
    deb = out / "cube-app-multiapp_0.0.0_all.deb"
    assert deb.is_file()

    contents = subprocess.run(
        ["dpkg-deb", "-c", str(deb)], capture_output=True, text=True, check=True
    ).stdout
    for path in (
        "./usr/share/cube/apps/multiapp/main.py",
        "./usr/share/cube/apps/multiapp/helper.py",
        "./usr/share/cube/apps/multiapp/other.py",
    ):
        assert path in contents, f"{path} missing from deb\n{contents}"
