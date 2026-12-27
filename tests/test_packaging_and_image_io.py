import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from glosstrace_ocr.image_io import clean_display_text, normalize_ancient_image


def test_offline_install_and_help():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        repo = shutil.copytree(REPO, work / "repo", ignore=shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", "build", "*.egg-info"
        ))
        env = work / "venv"
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", env], check=True
        )
        python = env / "bin" / "python"
        subprocess.run(
            [python, "-m", "pip", "install", "--no-index", "--no-deps",
             "--no-build-isolation", repo],
            cwd=work, check=True,
        )
        site = Path(subprocess.check_output(
            [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            cwd=work, text=True,
        ).strip())
        assert (site / "glosstrace_ocr" / "cli.py").is_file()
        assert not (site / "assets").exists()
        for command in ([python.parent / "glosstrace-ocr"], [python, repo / "cli.py"]):
            result = subprocess.run(
                [*command, "--help"], cwd=work, check=True, text=True, stdout=subprocess.PIPE
            )
            assert "glosstrace-ocr" in result.stdout
        subprocess.run([python, "-c", """
import sys
from pathlib import Path
import glosstrace_ocr
assert Path(glosstrace_ocr.__file__).is_relative_to(sys.prefix)
from glosstrace_ocr import clean_display_text, normalize_ancient_image
import glosstrace_ocr.cli
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert 'glosstrace_ocr.engine' not in sys.modules
"""], cwd=work, check=True)


def test_exif_orientation(tmp_path):
    path = tmp_path / "scan.jpg"
    image = Image.new("RGB", (32, 16), "white")
    image.paste("black", (0, 0, 16, 16))
    exif = Image.Exif()
    exif[274] = 6
    image.save(path, exif=exif)
    result = normalize_ancient_image(path)
    assert result.size == (16, 32)
    assert result.getpixel((8, 8)) == (0, 0, 0)
    assert result.getpixel((8, 24)) == (255, 255, 255)


def test_16_bit_tiff(tmp_path):
    path = tmp_path / "scan.tiff"
    image = Image.fromarray(np.array([[1024, 32768, 64512]], dtype=np.uint16))
    assert image.mode == "I;16"
    image.save(path)
    result = normalize_ancient_image(path)
    assert result.mode == "RGB"
    assert [result.getpixel((x, 0)) for x in range(3)] == [
        (0, 0, 0), (127, 127, 127), (255, 255, 255)
    ]


def test_transparent_png(tmp_path):
    path = tmp_path / "scan.png"
    image = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
    image.putpixel((1, 0), (10, 20, 30, 255))
    image.save(path)
    result = normalize_ancient_image(path.read_bytes())
    assert result.getpixel((0, 0)) == (255, 255, 255)
    assert result.getpixel((1, 0)) == (10, 20, 30)


def test_corrupt_image(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"broken")
    for src in (path, path.read_bytes()):
        with pytest.raises(ValueError):
            normalize_ancient_image(src)


def test_clean_display_text():
    assert clean_display_text(" 甲\\n乙\r\n丙\t丁 ") == "甲乙丙丁"
