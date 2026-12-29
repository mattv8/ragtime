from __future__ import annotations

import shlex
import unittest
from pathlib import Path

DOCKER_DIR = Path(__file__).resolve().parents[1] / "docker"


def _stage_environments(dockerfile: str) -> list[tuple[str, dict[str, str]]]:
    """Return each stage's name and the ENV values it sets or inherits from a local stage.

    Values from a base chosen by a build argument do not count: such a base can
    be a prebuilt image that lacks them.
    """
    stages: list[tuple[str, dict[str, str]]] = []
    for line in dockerfile.replace("\\\n", " ").splitlines():
        instruction, _, arguments = line.strip().partition(" ")
        if instruction == "FROM":
            base, *alias = arguments.split()
            stages.append((alias[-1] if alias else base, dict(dict(stages).get(base, {}))))
        elif instruction == "ENV" and stages:
            for assignment in shlex.split(arguments):
                name, _, value = assignment.partition("=")
                stages[-1][1][name] = value
    return stages


class DockerOnnxTelemetryTests(unittest.TestCase):
    """ONNX Runtime, used to detect code languages, reports to Microsoft unless told not to."""

    def _environments(self, name: str) -> list[tuple[str, dict[str, str]]]:
        path = DOCKER_DIR / name
        if not path.is_file():
            self.skipTest(f"docker/{name} is not mounted in this test environment")
        return _stage_environments(path.read_text(encoding="utf-8"))

    def test_server_and_test_stages_disable_onnx_runtime_telemetry(self) -> None:
        environments = dict(self._environments("Dockerfile"))
        for stage in ("production", "python-pytest", "python-test"):
            with self.subTest(stage=stage):
                self.assertEqual(environments[stage].get("ORT_DISABLE_TELEMETRY"), "1")

    def test_development_image_disables_onnx_runtime_telemetry(self) -> None:
        _name, environment = self._environments("Dockerfile.dev")[-1]
        self.assertEqual(environment.get("ORT_DISABLE_TELEMETRY"), "1")


if __name__ == "__main__":
    unittest.main()
