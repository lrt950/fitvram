"""The repo a Windows user clones has a license, ignore rules, and setup scripts."""

from __future__ import annotations

import unittest
from pathlib import Path

from fitvram.upstream import CUDA_BUILDS, LLAMA_CPP_TAG, release_url

REPO = Path(__file__).resolve().parents[1]


class RepoFileTests(unittest.TestCase):
    def test_license_and_gitignore(self) -> None:
        license_text = (REPO / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", license_text)
        self.assertIn("Permission is hereby granted", license_text)
        ignored = (REPO / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("*.gguf", ignored)
        self.assertIn("runtime/", ignored)
        self.assertIn(".env", ignored)

    def test_readme_covers_the_windows_workflow_in_chinese(self) -> None:
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme.startswith("# fitvram"))
        for phrase in (
            "Windows",
            "GGUF",
            "llama.cpp",
            "NVIDIA",
            "显存",
            "内存",
            "固态",
            "安装",
            "nvidia-smi",
            "CUDA",
            "WSL",
            "限制",
            "MIT",
        ):
            self.assertIn(phrase, readme, phrase)
        self.assertIn(LLAMA_CPP_TAG, readme)

    def test_setup_script_pins_the_same_llama_cpp_build(self) -> None:
        script = (REPO / "scripts" / "setup.ps1").read_text(encoding="utf-8")
        launch = (REPO / "scripts" / "launch.ps1").read_text(encoding="utf-8")
        self.assertIn(f'[string]$Tag = "{LLAMA_CPP_TAG}"', script)
        self.assertIn("nvidia-smi", script)
        self.assertIn("https://github.com/ggml-org/llama.cpp/releases/download/", script)
        self.assertIn("12.4", script)
        self.assertIn("13.5", script)
        self.assertIn("win-cuda-", script)
        self.assertIn("Windows", script)
        self.assertIn("WSL", script)
        self.assertTrue((REPO / "scripts" / "setup.cmd").is_file())
        self.assertTrue((REPO / "scripts" / "launch.cmd").is_file())
        self.assertIn("fitvram", launch)
        self.assertIn("-Model", launch)
        self.assertIn("--dry-run", launch)
        self.assertIn("FITVRAM_ROOT", launch)
        for cuda, asset in CUDA_BUILDS.items():
            self.assertIn(cuda, asset)
            self.assertIn(LLAMA_CPP_TAG, asset)
            self.assertTrue(release_url(cuda).endswith(asset))


if __name__ == "__main__":
    unittest.main()
