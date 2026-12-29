"""Regression contracts for protected-branch CI status checks."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
GITHUB_HOSTED_RUNNERS = frozenset({"ubuntu-latest", "ubuntu-24.04", "windows-2025", "macos-15"})


def _load_workflow(name: str) -> dict[str, Any]:
    workflow = yaml.load(
        (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )
    if not isinstance(workflow, dict):
        raise TypeError(f"Workflow {name} must be a mapping")
    return workflow


def _run_workflow_script(script: str, environment: dict[str, str]) -> int:
    with tempfile.NamedTemporaryFile() as output:
        result = subprocess.run(
            ["bash", "-e", "-c", script],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, **environment, "GITHUB_OUTPUT": output.name},
        )
    return result.returncode


def _find_step(job: dict[str, Any], **attributes: str) -> dict[str, Any]:
    return next(step for step in job["steps"] if all(step.get(key) == value for key, value in attributes.items()))


class CiWorkflowContractTests(unittest.TestCase):
    def _assert_github_hosted_runner(self, runner: Any) -> None:
        if not isinstance(runner, str):
            self.fail(f"Expected GitHub-hosted runner string, got {runner!r}")
        self.assertIn(runner, GITHUB_HOSTED_RUNNERS)

    def _assert_direct_job_uses_github_hosted_runners(self, job: dict[str, Any]) -> None:
        runs_on = job.get("runs-on")
        if runs_on != "${{ matrix.os }}":
            self._assert_github_hosted_runner(runs_on)
            return

        strategy = job.get("strategy")
        if not isinstance(strategy, dict):
            self.fail("matrix.os job must define a strategy mapping")
        matrix = strategy.get("matrix")
        if not isinstance(matrix, dict):
            self.fail("matrix.os job must define a strategy.matrix mapping")
        if "os" in matrix:
            matrix_os = matrix["os"]
            if not isinstance(matrix_os, list):
                self.fail(f"strategy.matrix.os must be a list, got {matrix_os!r}")
            for runner in matrix_os:
                self._assert_github_hosted_runner(runner)

        include = matrix.get("include")
        if not isinstance(include, list) or not include:
            self.fail("matrix.os job must define a non-empty strategy.matrix.include list")
        for entry in include:
            if not isinstance(entry, dict):
                self.fail(f"strategy.matrix.include entry must be a mapping, got {entry!r}")
            self._assert_github_hosted_runner(entry.get("os"))

    def test_pull_request_jobs_run_on_github_hosted_machines(self) -> None:
        """Unmerged pull request code must not run on servers that also sign releases."""
        for workflow_file in (ROOT / ".github" / "workflows").glob("*.yml"):
            workflow = _load_workflow(workflow_file.name)
            if "pull_request" not in workflow.get("on", {}):
                continue
            for job_id, job in workflow["jobs"].items():
                with self.subTest(workflow=workflow_file.name, job=job_id):
                    if "uses" in job:
                        self.assertTrue(job["uses"].startswith("./.github/workflows/"))
                        called = _load_workflow(Path(job["uses"]).name)
                        runner = job.get("with", {}).get("runner")
                        for called_job in called["jobs"].values():
                            self.assertEqual(called_job["runs-on"], "${{ inputs.runner || 'self-hosted' }}")
                            self.assertEqual(runner, "ubuntu-latest")
                    else:
                        self._assert_direct_job_uses_github_hosted_runners(job)

    def test_pull_request_runner_check_rejects_unapproved_runners(self) -> None:
        rejected_jobs: tuple[tuple[str, dict[str, Any]], ...] = (
            ("self-hosted string", {"runs-on": "self-hosted"}),
            ("runner label list", {"runs-on": ["self-hosted", "linux"]}),
            ("unknown runner label", {"runs-on": "ubuntu-22.04"}),
            ("arbitrary expression", {"runs-on": "${{ inputs.runner }}"}),
            ("matrix without include", {"runs-on": "${{ matrix.os }}", "strategy": {"matrix": {"os": ["ubuntu-24.04"]}}}),
            ("empty matrix include", {"runs-on": "${{ matrix.os }}", "strategy": {"matrix": {"include": []}}}),
            (
                "unapproved top-level matrix os",
                {
                    "runs-on": "${{ matrix.os }}",
                    "strategy": {"matrix": {"os": ["self-hosted"], "include": [{"os": "ubuntu-24.04"}]}},
                },
            ),
            (
                "unapproved matrix include os",
                {
                    "runs-on": "${{ matrix.os }}",
                    "strategy": {"matrix": {"include": [{"os": "ubuntu-24.04"}, {"os": "self-hosted"}]}},
                },
            ),
            (
                "matrix include missing os",
                {"runs-on": "${{ matrix.os }}", "strategy": {"matrix": {"include": [{"target": "linux-x64"}]}}},
            ),
        )
        for case, job in rejected_jobs:
            with self.subTest(case=case):
                with self.assertRaises(AssertionError):
                    self._assert_direct_job_uses_github_hosted_runners(job)

    def test_release_builds_stay_on_the_build_servers(self) -> None:
        for name in ("quality.yml", "base-images.yml"):
            self.assertEqual(_load_workflow(name)["on"]["workflow_call"]["inputs"]["runner"]["default"], "self-hosted")
        for job in _load_workflow("build-container.yml")["jobs"].values():
            self.assertNotIn("runner", job.get("with", {}))
            if "runs-on" in job:
                self.assertEqual(job["runs-on"], "self-hosted")

    def test_ci_is_pull_request_only_and_gate_fails_closed(self) -> None:
        ci = _load_workflow("ci.yml")
        self.assertNotIn("push", ci["on"])
        ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertNotIn("secrets: inherit", ci_text)

        gate = ci["jobs"]["gate"]
        self.assertEqual(gate["name"], "CI Gate")
        self.assertIn("always()", gate["if"])
        self.assertEqual(gate["needs"], ["bases", "quality"])
        gate_step = gate["steps"][0]
        script = gate_step["run"]
        self.assertNotIn("needs.", script)
        for name in (
            "BASES_RESULT",
            "QUALITY_RESULT",
            "BACKEND_RESULT",
            "FRONTEND_RESULT",
            "STORAGE_RESULT",
            "SOLIDWORKS_RESULT",
        ):
            self.assertIn(name, gate_step["env"])
            self.assertIn(f'"${name}"', script)

        success = {
            "BASES_RESULT": "success",
            "QUALITY_RESULT": "success",
            "BACKEND_RESULT": "success",
            "FRONTEND_RESULT": "success",
            "STORAGE_RESULT": "success",
            "SOLIDWORKS_RESULT": "success",
        }
        self.assertEqual(_run_workflow_script(script, success), 0)
        for name in success:
            for result in ("failure", "cancelled", "skipped", ""):
                with self.subTest(output=name, result=result):
                    failed = {**success, name: result}
                    self.assertNotEqual(_run_workflow_script(script, failed), 0)

    def test_base_image_access_is_read_only_for_pr_and_ci_calls(self) -> None:
        base = _load_workflow("base-images.yml")
        access_step = base["jobs"]["access"]["steps"][0]
        script = access_step["run"]
        self.assertEqual(access_step["id"], "access")

        cases = (
            ("pull_request", "true", "owner/repo", "owner/repo", "false"),
            ("pull_request", "false", "owner/repo", "owner/repo", "false"),
            ("workflow_dispatch", "false", "", "owner/repo", "false"),
            ("workflow_dispatch", "", "", "owner/repo", "true"),
            ("push", "true", "", "owner/repo", "true"),
        )
        for event, requested, pr_repository, repository, expected in cases:
            with self.subTest(event=event, requested=requested):
                with tempfile.NamedTemporaryFile() as output:
                    result = subprocess.run(
                        ["bash", "-e", "-c", script],
                        check=False,
                        capture_output=True,
                        text=True,
                        env={
                            **os.environ,
                            "EVENT_NAME": event,
                            "REQUESTED": requested,
                            "PR_REPOSITORY": pr_repository,
                            "REPOSITORY": repository,
                            "GITHUB_OUTPUT": output.name,
                        },
                    )
                    output.seek(0)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"can_publish={expected}", output.read().decode())

        self.assertIn("can_publish == 'true'", base["jobs"]["build"]["if"])
        resolve_steps = base["jobs"]["resolve"]["steps"]
        self.assertFalse(any(step.get("uses") == "./.github/actions/managed-buildx" for step in resolve_steps))
        self.assertFalse(any("setup-buildx" in step.get("uses", "") for step in resolve_steps))
        buildx_version = next(step for step in resolve_steps if step.get("name") == "Verify Buildx CLI")
        self.assertEqual(buildx_version["run"], "docker buildx version")
        self.assertTrue(any(step.get("uses") == "./.github/actions/managed-buildx" for step in base["jobs"]["build"]["steps"]))
        read_only_resolve = next(step for step in resolve_steps if step.get("id") == "empty-images")
        self.assertNotIn("buildx imagetools inspect", read_only_resolve["run"])

        trusted_resolve = next(step for step in resolve_steps if step.get("id") == "digest-images")
        with tempfile.TemporaryDirectory() as directory:
            docker_log = Path(directory) / "docker.log"
            fake_docker = Path(directory) / "docker"
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                'printf \'%s\\n\' "$*" >> "$DOCKER_LOG"\n'
                'if [ "$1 $2" = "buildx version" ]; then printf "buildx v0.0.0\\n"; exit 0; fi\n'
                'if [ "$1 $2 $3" != "buildx imagetools inspect" ]; then exit 1; fi\n'
                'if [ "$DOCKER_MODE" = "anonymous-failure" ]; then printf "denied\\n" >&2; exit 1; fi\n'
                'if [ "$DOCKER_MODE" = "invalid-digest" ]; then printf "sha256:invalid\\n"; exit 0; fi\n'
                'printf "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\\n"\n',
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            environment = {
                "PATH": f"{directory}:{os.environ['PATH']}",
                "DOCKER_LOG": str(docker_log),
                "FRONTEND": "registry/frontend",
                "PYTHON_CI": "registry/python-ci",
                "PRODUCTION": "registry/production",
                "RUNTIME": "registry/runtime",
            }
            for script, mode, expected_status, expected_outputs in (
                (
                    trusted_resolve["run"],
                    "success",
                    0,
                    "frontend_image=registry/frontend@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
                    "python_ci_image=registry/python-ci@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
                    "production_image=registry/production@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"
                    "runtime_image=registry/runtime@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n",
                ),
                (trusted_resolve["run"], "invalid-digest", 1, ""),
                (
                    read_only_resolve["run"],
                    "anonymous-failure",
                    0,
                    "frontend_image=\npython_ci_image=\nproduction_image=\nruntime_image=\n",
                ),
                (
                    read_only_resolve["run"],
                    "success",
                    0,
                    "frontend_image=\npython_ci_image=\nproduction_image=\nruntime_image=\n",
                ),
                (
                    read_only_resolve["run"],
                    "invalid-digest",
                    0,
                    "frontend_image=\npython_ci_image=\nproduction_image=\nruntime_image=\n",
                ),
            ):
                with self.subTest(mode=mode):
                    docker_log.write_text("", encoding="utf-8")
                    with tempfile.NamedTemporaryFile() as output:
                        result = subprocess.run(
                            ["bash", "-e", "-c", script],
                            check=False,
                            capture_output=True,
                            text=True,
                            env={**os.environ, **environment, "DOCKER_MODE": mode, "GITHUB_OUTPUT": output.name},
                        )
                        output.seek(0)
                        self.assertEqual(result.returncode, expected_status, result.stderr)
                        self.assertEqual(output.read().decode(), expected_outputs)
                    if script == read_only_resolve["run"]:
                        self.assertEqual(docker_log.read_text(encoding="utf-8"), "")

            docker_log.write_text("", encoding="utf-8")
            version_result = subprocess.run(
                ["bash", "-e", "-c", buildx_version["run"]],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, **environment, "DOCKER_MODE": "success"},
            )
            self.assertEqual(version_result.returncode, 0, version_result.stderr)
            self.assertEqual(docker_log.read_text(encoding="utf-8").splitlines(), ["buildx version"])

    def test_build_container_revalidates_main_before_stable_publication(self) -> None:
        workflow = _load_workflow("build-container.yml")
        self.assertNotIn("pull_request", workflow["on"])
        self.assertNotIn("workflow_call", workflow["on"])
        self.assertNotIn("paths", workflow["on"]["push"])
        jobs = workflow["jobs"]
        self.assertIn("quality", jobs)
        self.assertIn("main-release-guard", jobs)
        self.assertIn("release-plan", jobs)
        self.assertEqual(jobs["quality"]["uses"], "./.github/workflows/quality.yml")
        self.assertIn("main-release-guard", jobs["quality"]["needs"])
        zero_guard = jobs["main-release-guard"]["steps"][0]["run"]
        self.assertIn("0000000000000000000000000000000000000000", zero_guard)
        self.assertEqual(jobs["release-plan"]["permissions"]["pull-requests"], "read")
        self.assertIn("git fetch --force --tags", jobs["release-plan"]["steps"][-1]["run"])
        promotion = jobs["promote"]
        self.assertIn("quality", promotion["needs"])
        self.assertIn("release-plan", promotion["needs"])
        self.assertIn("needs.quality.outputs.backend_result == 'success'", promotion["if"])
        self.assertIn("needs.quality.outputs.frontend_result == 'success'", promotion["if"])
        self.assertIn("needs.quality.outputs.storage_result == 'success'", promotion["if"])
        self.assertIn("candidate-main", promotion["needs"])
        stale_guard = next(step for step in promotion["steps"] if step.get("name") == "Reject stale branch ref")
        self.assertIn("git ls-remote", stale_guard["run"])
        self.assertTrue(any("cosign" in step.get("uses", "") for step in promotion["steps"]))
        stable = next(step for step in promotion["steps"] if step.get("name") == "Publish stable digest-pinned release")
        self.assertIn("github.ref_name == 'main'", stable["if"])
        self.assertIn("publish_release.py", stable["run"])
        self.assertNotIn("COSIGN_PUBLIC_KEY", stable["env"])
        legacy = next(step for step in promotion["steps"] if step.get("name") == "Maintain legacy image only")
        self.assertIn("cosign verify", legacy["run"])
        self.assertIn("cosign public-key --key env://COSIGN_PRIVATE_KEY", legacy["run"])
        self.assertIn("$APP:legacy", legacy["run"])
        beta = next(step for step in promotion["steps"] if step.get("name") == "Promote beta candidates")
        self.assertIn("github.ref_name == 'beta'", beta["if"])
        self.assertIn("$APP_TAGS", beta["run"])

    def test_quality_runs_frontend_and_storage_tests_with_read_only_caches(self) -> None:
        quality = _load_workflow("quality.yml")
        self.assertEqual(quality["on"]["workflow_call"]["outputs"]["storage_result"]["value"], "${{ jobs.storage.outputs.result }}")
        jobs = quality["jobs"]
        storage = jobs["storage"]
        self.assertEqual(storage["name"], "Storage Tests")
        storage_build = next(step for step in storage["steps"] if step.get("name") == "Storage Maven tests")
        self.assertEqual(storage_build["with"]["file"], "./docker/Dockerfile.storage")
        self.assertEqual(storage_build["with"]["target"], "storage-test")
        self.assertIn("MAVEN_SKIP_TESTS=1", storage_build["with"]["build-args"])
        self.assertIn("buildcache-storage-{0}", storage_build["with"]["cache-from"])
        self.assertIn("inputs.cache_scope", storage_build["with"]["cache-from"])

        frontend_steps = jobs["frontend"]["steps"]
        eslint_index = next(index for index, step in enumerate(frontend_steps) if step.get("name") == "Frontend ESLint")
        vitest_index = next(index for index, step in enumerate(frontend_steps) if step.get("name") == "Frontend Vitest")
        build_index = next(index for index, step in enumerate(frontend_steps) if step.get("name") == "Build frontend")
        self.assertLess(eslint_index, vitest_index)
        self.assertLess(vitest_index, build_index)
        self.assertEqual(frontend_steps[vitest_index]["with"]["target"], "frontend-test")
        self.assertIn("FRONTEND_DEPS_IMAGE", frontend_steps[vitest_index]["with"]["build-args"])

        for job in jobs.values():
            for step in job.get("steps", []):
                if step.get("uses") == "docker/login-action@v3":
                    self.assertEqual(step.get("if"), "inputs.use_harbor")
                if step.get("uses", "").startswith("docker/build-push-action@"):
                    cache_from = step.get("with", {}).get("cache-from")
                    if cache_from and "hub.docker.visnovsky.us" in cache_from:
                        self.assertIn("inputs.use_harbor", cache_from)
                    cache_to = step.get("with", {}).get("cache-to")
                    if cache_to:
                        self.assertIn("inputs.use_harbor", cache_to)

    def test_beta_saves_the_mypy_cache_that_pull_requests_and_releases_restore(self) -> None:
        """Pull requests and releases start from what a beta push saved, so both jobs must run the same check."""
        cache = _load_workflow("mypy-cache.yml")
        self.assertEqual(set(cache["on"]), {"push"})
        self.assertEqual(cache["on"]["push"]["branches"], ["beta"])
        cache_job = next(iter(cache["jobs"].values()))
        self.assertEqual(cache_job["runs-on"], "ubuntu-latest")

        build_container = _load_workflow("build-container.yml")
        for job in build_container["jobs"].values():
            self.assertNotIn("mypy-cache.yml", job.get("uses", ""))

        analysis = _load_workflow("quality.yml")["jobs"]["backend-analysis"]
        analysis_build = _find_step(analysis, name="Build shared backend check image")
        cache_build = _find_step(cache_job, name="Build shared backend check image")
        self.assertIn("type=gha,scope=python-ci", analysis_build["with"]["cache-from"])
        self.assertEqual(cache_build["with"]["cache-from"], "type=gha,scope=python-ci")
        self.assertEqual(cache_build["with"]["cache-to"], "type=gha,scope=python-ci,mode=max")
        self.assertEqual(cache_build["with"]["file"], analysis_build["with"]["file"])
        self.assertEqual(cache_build["with"]["target"], analysis_build["with"]["target"])

        restore = _find_step(cache_job, id="mypy-cache")
        self.assertEqual(restore["with"], _find_step(analysis, id="mypy-cache")["with"])
        save = _find_step(cache_job, name="Save mypy cache")
        self.assertEqual(save["with"], _find_step(analysis, name="Save mypy cache")["with"])
        self.assertNotIn("if", save, "a failed or cancelled type check must not replace the last good cache")
        self.assertNotIn("secrets.", (ROOT / ".github" / "workflows" / "mypy-cache.yml").read_text(encoding="utf-8"))

        type_check = _find_step(cache_job, name="Mypy type check")
        self.assertEqual(type_check["run"], _find_step(analysis, name="Mypy type check")["run"])
        self.assertEqual(type_check["env"]["MYPY_SCOPE"], "all")

    def test_pull_requests_without_a_type_check_do_not_save_an_empty_mypy_cache(self) -> None:
        """A pull request finds its own cache first, so an empty one would hide the full one from beta."""
        analysis = _load_workflow("quality.yml")["jobs"]["backend-analysis"]
        save = _find_step(analysis, name="Save mypy cache")
        self.assertIn("needs.scope.outputs.mypy_scope != 'none'", save["if"])

    def test_frontend_waits_for_scope_and_backend_analysis(self) -> None:
        quality = _load_workflow("quality.yml")
        self.assertEqual(quality["jobs"]["frontend"]["needs"], ["scope", "backend-analysis"])

    def test_backend_analysis_reads_the_published_python_ci_dependency_cache(self) -> None:
        base = _load_workflow("base-images.yml")
        publisher = next(entry for entry in base["jobs"]["build"]["strategy"]["matrix"]["include"] if entry["kind"] == "python-ci-deps")
        publisher_build = next(step for step in base["jobs"]["build"]["steps"] if step.get("name") == "Build and push missing or refreshed base")
        self.assertIn("buildcache-${{ matrix.kind }}", publisher_build["with"]["cache-to"])

        quality = _load_workflow("quality.yml")
        analysis_steps = quality["jobs"]["backend-analysis"]["steps"]
        analysis_build = next(step for step in analysis_steps if step.get("name") == "Build shared backend check image")
        cache_from = analysis_build["with"]["cache-from"]
        dependency_cache = f"type=registry,ref=hub.docker.visnovsky.us/library/ragtime-base:buildcache-{publisher['kind']}"
        self.assertIn(dependency_cache, cache_from)
        self.assertIn("inputs.use_harbor", cache_from)
        self.assertIn("inputs.use_harbor", analysis_build["with"]["cache-to"])
        login = next(step for step in analysis_steps if step.get("uses") == "docker/login-action@v3")
        self.assertEqual(login["if"], "inputs.use_harbor")

    def test_backend_pytest_respects_runner_memory_budget(self) -> None:
        quality = _load_workflow("quality.yml")
        pytest_step = next(step for step in quality["jobs"]["backend-analysis"]["steps"] if step.get("name") == "Pytest suite")
        self.assertTrue(pytest_step["run"].rstrip().endswith("&& python -m pytest tests'"))
        self.assertIn("--memory=5g", pytest_step["run"])
        self.assertIn("--memory-swap=6g", pytest_step["run"])

    def test_backend_pyright_sets_node_heap_limit(self) -> None:
        analysis = _load_workflow("quality.yml")["jobs"]["backend-analysis"]
        pyright_step = _find_step(analysis, name="Pyright problem check")
        self.assertIn("-e NODE_OPTIONS=--max-old-space-size=4096", pyright_step["run"])

    def test_backend_analysis_removes_named_check_container_before_image(self) -> None:
        quality = _load_workflow("quality.yml")
        steps = quality["jobs"]["backend-analysis"]["steps"]
        check_steps = [step for step in steps if step.get("name") in {"Mypy type check", "Pyright problem check", "Duplicate code check", "Pytest suite"}]
        self.assertEqual(len(check_steps), 4)
        for step in check_steps:
            with self.subTest(check=step["name"]):
                self.assertEqual(
                    step["env"]["CHECK_CONTAINER"],
                    "${{ steps.buildx.outputs.builder_name }}-check",
                )
                self.assertIn('docker run --rm --name "$CHECK_CONTAINER"', step["run"])

        cleanup_index = next(index for index, step in enumerate(steps) if step.get("name") == "Remove backend analysis check container")
        image_cleanup_index = next(index for index, step in enumerate(steps) if step.get("name") == "Remove shared backend check image")
        cleanup = steps[cleanup_index]
        self.assertEqual(cleanup["if"], "always()")
        self.assertEqual(cleanup["env"]["BUILDER_NAME"], "${{ steps.buildx.outputs.builder_name }}")
        self.assertIn('[ -z "$BUILDER_NAME" ]', cleanup["run"])
        self.assertIn('CHECK_CONTAINER="${BUILDER_NAME}-check"', cleanup["run"])
        self.assertIn('docker container inspect "$CHECK_CONTAINER"', cleanup["run"])
        self.assertIn('docker rm -f "$CHECK_CONTAINER"', cleanup["run"])
        self.assertLess(cleanup_index, image_cleanup_index)

        image_cleanup = steps[image_cleanup_index]
        self.assertEqual(image_cleanup["env"]["IMAGE_TAG"], "${{ steps.buildx.outputs.image_tag }}")
        self.assertIn('[ -z "$IMAGE_TAG" ]', image_cleanup["run"])
        self.assertIn('docker image rm "$IMAGE_TAG"', image_cleanup["run"])

        with tempfile.TemporaryDirectory() as directory:
            docker_log = Path(directory) / "docker.log"
            fake_docker = Path(directory) / "docker"
            fake_docker.write_text(
                "#!/usr/bin/env bash\n"
                'printf \'%s\\n\' "$*" >> "$DOCKER_LOG"\n'
                'if [ "$1 $2" = "container inspect" ]; then exit "$DOCKER_INSPECT_STATUS"; fi\n'
                'if [ "$1 $2" = "rm -f" ]; then exit 0; fi\n'
                "exit 1\n",
                encoding="utf-8",
            )
            fake_docker.chmod(0o755)
            environment = {
                "PATH": f"{directory}:{os.environ['PATH']}",
                "DOCKER_LOG": str(docker_log),
            }
            for builder_name, inspect_status, expected_commands in (
                ("managed", "0", ["container inspect managed-check", "rm -f managed-check"]),
                ("managed", "1", ["container inspect managed-check"]),
                ("", "0", []),
            ):
                with self.subTest(builder_name=builder_name, inspect_status=inspect_status):
                    docker_log.write_text("", encoding="utf-8")
                    result = subprocess.run(
                        ["bash", "-e", "-c", cleanup["run"]],
                        check=False,
                        capture_output=True,
                        text=True,
                        env={
                            **os.environ,
                            **environment,
                            "BUILDER_NAME": builder_name,
                            "DOCKER_INSPECT_STATUS": inspect_status,
                        },
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(docker_log.read_text(encoding="utf-8").splitlines(), expected_commands)

    def test_managed_buildx_sites_have_scopes_and_builder_permissions_are_read_only(self) -> None:
        builder_sites = 0
        for workflow_name in ("base-images.yml", "quality.yml", "build-container.yml", "mypy-cache.yml"):
            workflow = _load_workflow(workflow_name)
            self.assertEqual(workflow["permissions"]["actions"], "read")
            for job in workflow["jobs"].values():
                for step in job.get("steps", []):
                    if step.get("uses") == "./.github/actions/managed-buildx":
                        builder_sites += 1
                        self.assertIn("scope", step.get("with", {}))
        self.assertGreater(builder_sites, 0)

    def test_managed_buildx_preflight_rounds_buildkit_minimum_to_gib(self) -> None:
        action = yaml.load(
            (ROOT / ".github" / "actions" / "managed-buildx" / "action.yml").read_text(encoding="utf-8"),
            Loader=yaml.BaseLoader,
        )
        minimum_gib = int(action["inputs"]["min-free-gib"]["default"])
        buildkit_config = (ROOT / "docker" / "buildkitd.ci.toml").read_text(encoding="utf-8")
        match = re.search(r'minFreeSpace = "(\d+)GB"', buildkit_config)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertGreater(minimum_gib * 1024**3, int(match.group(1)) * 1000**3)

    def test_workflows_contain_no_hardcoded_usernames(self) -> None:
        for workflow_file in (ROOT / ".github" / "workflows").glob("*.yml"):
            with self.subTest(workflow=workflow_file.name):
                self.assertNotIn("mattv8", workflow_file.read_text(encoding="utf-8"))

    def test_all_workflow_bash_scripts_are_syntactically_valid(self) -> None:
        """Catch missing loop/conditional terminators in workflow shell scripts."""
        for workflow_file in (ROOT / ".github" / "workflows").glob("*.yml"):
            workflow = _load_workflow(workflow_file.name)
            for job_id, job in workflow.get("jobs", {}).items():
                for step_idx, step in enumerate(job.get("steps", [])):
                    shell = step.get("shell", "bash")
                    if not isinstance(shell, str) or shell.split()[0] not in {"bash", "sh"}:
                        continue
                    run_script = step.get("run")
                    if not isinstance(run_script, str):
                        continue
                    sanitized = re.sub(r"\$\{\{.*?\}\}", "${_placeholder_}", run_script, flags=re.DOTALL)
                    result = subprocess.run(["bash", "-n"], input=sanitized, capture_output=True, text=True)
                    self.assertEqual(
                        result.returncode,
                        0,
                        f"Bash syntax error in {workflow_file.name} job '{job_id}' step {step_idx}: {result.stderr}",
                    )


if __name__ == "__main__":
    unittest.main()
