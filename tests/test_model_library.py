"""Offline model discovery. Run with a built executable as the first argument."""
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from model_library import resolve_model

EXE = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" and len(sys.argv) > 1 else None


class Library(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "model library"
        self.model = self.root / "family" / "nested" / "example.vklm"
        self.model.parent.mkdir(parents=True)
        self.model.write_bytes(struct.pack("<8sII", b"VKLLM001", 2, 1))
        self.draft = self.root / "draft.dflash"
        self.draft.touch()
        self.ini = self.work / "settings" / "empty.ini"
        self.ini.parent.mkdir()
        self.ini.touch()

    def cli(self, *args, fail=False, exe=EXE, env=None):
        if exe is None:
            self.skipTest("supply vkllm executable")
        e = dict(os.environ, HF_HUB_OFFLINE="1")
        e.pop("VKLLM_MODELS_DIR", None)
        if env is not None:
            e["VKLLM_MODELS_DIR"] = str(env)
        cmd = [exe, "--config", self.ini, *args]
        r = subprocess.run(cmd, cwd=self.work, env=e, capture_output=True,
                           stdin=subprocess.DEVNULL, timeout=15, encoding="utf-8")
        self.assertEqual(r.returncode != 0, fail, r.stdout + r.stderr)
        return r.stdout + r.stderr

    def test_inventory(self):
        (self.root / "a.q4pc").touch()
        (self.root / "upper.GGUF").touch()
        try:
            (self.model.parent / "cycle").symlink_to(self.root, target_is_directory=True)
        except OSError:
            pass  # Windows systems may disallow unprivileged symlinks.
        out = self.cli("--list-models", "--models-dir", self.root)
        self.assertEqual(out.count(self.model.name), 1)
        self.assertIn("a.q4pc", out)
        self.assertIn("upper.GGUF", out)
        self.assertNotIn(self.draft.name, out)
        self.assertNotIn(self.model.name, self.cli("--list-models", env=""))

    def test_unique_and_ambiguous(self):
        args = ["--show-config", "-m", self.model.name, "--draft-model", self.draft.name]
        out = self.cli(*args, env=self.root)
        self.assertIn(str(self.model), out)
        self.assertIn(str(self.draft), out)
        duplicate = self.root / self.model.name
        shutil.copyfile(self.model, duplicate)
        self.assertIn("Ambiguous", self.cli(*args, env=self.root, fail=True))
        for path in [self.model, self.model.relative_to(self.root)]:
            self.assertIn(str(self.model), self.cli("--show-config", "-m", path, env=self.root))
        shutil.copyfile(self.model, self.ini.parent / self.model.name)
        self.assertIn(str(self.ini.parent / self.model.name), self.cli(*args, env=self.root))
        shutil.copyfile(self.model, self.work / self.model.name)
        self.assertIn('model = "example.vklm"', self.cli(*args, env=self.root))

    def test_precedence(self):
        self.ini.write_text("models_dir = ../model library\nmodel = example.vklm\n")
        self.assertIn(self.model.name, self.cli("--list-models", env=self.work / "absent"))
        self.assertNotIn(self.model.name, self.cli("--list-models", "--models-dir", self.ini.parent))
        self.assertIn("Cannot completely scan", self.cli("--list-models", "--models-dir",
                                                        self.work / "missing", fail=True))

    def test_portable_locator(self):
        if EXE is None:
            self.skipTest("supply vkllm executable")
        exe = self.work / EXE.name
        shutil.copy2(EXE, exe)
        locator = exe.with_name("vkllm-models.ini")
        locator.write_text("models_dir = model library\n", encoding="utf-8-sig")
        self.assertIn(self.model.name, self.cli("--list-models", exe=exe))
        self.assertNotIn(self.model.name, self.cli("--list-models", exe=exe, env=""))
        locator.write_text("threads = 12\n")
        self.assertIn("Invalid models_dir", self.cli("--list-models", exe=exe, fail=True))

    def test_python_helper(self):
        with patch.dict(os.environ, VKLLM_MODELS_DIR=str(self.root)):
            name = self.work / self.model.name
            self.assertEqual(resolve_model(name, "vkllm"), self.model.resolve())
            shutil.copyfile(self.model, self.root / self.model.name)
            with self.assertRaises(ValueError):
                resolve_model(name, "vkllm")


if __name__ == "__main__":
    unittest.main()
