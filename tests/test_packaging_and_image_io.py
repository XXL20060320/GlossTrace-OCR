import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from glosstrace_ocr.image_io import clean_display_text, normalize_ancient_image


class TestPackagingAndImageIO(unittest.TestCase):
    def test_offline_install_and_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            repo = shutil.copytree(
                REPO,
                work / "repo",
                ignore=shutil.ignore_patterns(
                    ".git", ".venv", "__pycache__", "build", "*.egg-info", "weights", "models"
                ),
            )
            env = work / "venv"
            subprocess.run(
                [sys.executable, "-m", "venv", "--system-site-packages", env],
                check=True,
            )
            if os.name == "nt":
                scripts_dir = env / "Scripts"
                python = scripts_dir / "python.exe"
                entry_script = scripts_dir / "glosstrace-ocr.exe"
            else:
                scripts_dir = env / "bin"
                python = scripts_dir / "python"
                entry_script = scripts_dir / "glosstrace-ocr"

            import sysconfig

            outer_site = sysconfig.get_path("purelib")
            child_site = Path(
                subprocess.check_output(
                    [
                        python,
                        "-c",
                        "import sysconfig; print(sysconfig.get_path('purelib'))",
                    ],
                    cwd=work,
                    text=True,
                ).strip()
            )
            if outer_site and Path(outer_site).resolve() != child_site.resolve():
                (child_site / "_outer_venv_bridge.pth").write_text(
                    f"{outer_site}\n", encoding="utf-8"
                )

            subprocess.run(
                [
                    python,
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--no-deps",
                    "--no-build-isolation",
                    repo,
                ],
                cwd=work,
                check=True,
            )
            site = Path(
                subprocess.check_output(
                    [
                        python,
                        "-c",
                        "import sysconfig; print(sysconfig.get_path('purelib'))",
                    ],
                    cwd=work,
                    text=True,
                ).strip()
            )
            self.assertTrue((site / "glosstrace_ocr" / "cli.py").is_file())
            self.assertFalse((site / "assets").exists())
            for command in ([entry_script], [python, repo / "cli.py"]):
                result = subprocess.run(
                    [*command, "--help"],
                    cwd=work,
                    check=True,
                    text=True,
                    stdout=subprocess.PIPE,
                )
                self.assertIn("glosstrace-ocr", result.stdout)
            subprocess.run(
                [
                    python,
                    "-c",
                    """
import sys
from pathlib import Path
import glosstrace_ocr
assert Path(glosstrace_ocr.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert set(glosstrace_ocr.__all__).issubset(set(dir(glosstrace_ocr)))
from glosstrace_ocr import clean_display_text, normalize_ancient_image
import glosstrace_ocr.cli
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
assert 'glosstrace_ocr.engine' not in sys.modules
""",
                ],
                cwd=work,
                check=True,
            )

    def test_exif_orientation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.jpg"
            image = Image.new("RGB", (32, 16), "white")
            image.paste("black", (0, 0, 16, 16))
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, exif=exif)
            result = normalize_ancient_image(path)
            self.assertEqual(result.size, (16, 32))
            self.assertEqual(result.getpixel((8, 8)), (0, 0, 0))
            self.assertEqual(result.getpixel((8, 24)), (255, 255, 255))

    def test_16_bit_tiff(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.tiff"
            image = Image.fromarray(np.array([[1024, 32768, 64512]], dtype=np.uint16))
            self.assertEqual(image.mode, "I;16")
            image.save(path)
            result = normalize_ancient_image(path)
            self.assertEqual(result.mode, "RGB")
            self.assertEqual(
                [result.getpixel((x, 0)) for x in range(3)],
                [(0, 0, 0), (127, 127, 127), (255, 255, 255)],
            )

    def test_transparent_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.png"
            image = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
            image.putpixel((1, 0), (10, 20, 30, 255))
            image.save(path)
            result = normalize_ancient_image(path.read_bytes())
            self.assertEqual(result.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(result.getpixel((1, 0)), (10, 20, 30))

    def test_corrupt_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jpg"
            path.write_bytes(b"broken")
            for src in (path, path.read_bytes()):
                with self.assertRaises(ValueError):
                    normalize_ancient_image(src)

    def test_clean_display_text(self):
        self.assertEqual(clean_display_text(" 甲\\n乙\r\n丙\t丁 "), "甲乙丙丁")


if __name__ == "__main__":
    unittest.main()
