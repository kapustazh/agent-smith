import asyncio
from pathlib import Path
import shlex
import tempfile
from uuid import uuid4

from anyio import CancelScope
from fastmcp.exceptions import ToolError

from src.config_model import SandboxConfig
from src.docker_process import OutputSection, ProcessResult, capture
from src.swebench_tools import RepositoryTools


TEST_OUTPUT_MARKERS = (">>>>> Start Test Output", ">>>>> End Test Output")


class DockerSession:
    def __init__(
        self, docker_image: str, eval_script: str, config: SandboxConfig,
    ) -> None:
        self.docker_image = docker_image
        self.eval_script = eval_script
        self.config = config
        # SWE-bench images keep the repository here. TESTBED_PATH is the
        # host checkout used when no container is running.
        self.workdir = "/testbed"
        self.directory = tempfile.TemporaryDirectory(prefix="smith-swe-")
        self.root = Path(self.directory.name).resolve() / "repo"
        self.root.mkdir()
        self.containers: dict[str, Path | None] = {}
        self.images: set[str] = set()
        self.container = ""
        self.base = ""
        self.lock = asyncio.Lock()
        self.repository = RepositoryTools(
            self.root, config, Path(self.workdir),
        )

    async def _control(
        self, *arguments: str, check: bool = True, timeout: float = 30,
    ) -> str:
        try:
            with CancelScope(shield=True):
                result = await capture(
                    ["docker", *arguments], timeout, 4096,
                )
        except FileNotFoundError:
            raise self.repository._error(
                "Docker is missing. Install and start Docker.")
        if check and (result.exit_code != 0 or result.timed_out):
            raise self.repository._error(
                (result.stderr or result.stdout or "Docker operation failed.")
                [:self.config.max_output_chars],
            )
        return result.stdout.strip()

    async def _create(
        self, workspace: Path | None, image: str | None = None,
    ) -> str:
        name = "smith-swe-" + uuid4().hex
        self.containers[name] = workspace
        arguments = [
            "create", "--name", name, "--network", "none",
            "--memory", f"{self.config.max_memory_mb}m",
            "--memory-swap", f"{self.config.max_memory_mb}m",
            "--pids-limit", "128",
            "--cap-drop", "ALL",
            "--cap-add", "DAC_OVERRIDE", "--security-opt",
            "no-new-privileges", "--entrypoint", "/bin/sh",
            "--workdir", self.workdir,
        ]
        if workspace is not None:
            arguments.extend([
                "--mount",
                f"type=bind,src={workspace},dst={self.workdir}",
            ])
        arguments.extend([
            "--", image or self.docker_image, "-c",
            "while :; do sleep 3600; done",
        ])
        try:
            await self._control(*arguments)
        except BaseException:
            with CancelScope(shield=True):
                await asyncio.shield(self._remove(name))
            raise
        return name

    async def start(self) -> None:
        if not self.docker_image.strip():
            raise self.repository._error(
                "Task docker_image must not be empty.")
        try:
            await self._control(
                "image", "inspect", "--", self.docker_image,
            )
        except ToolError as error:
            if "no such image" not in str(error).lower():
                raise self.repository._error(
                    f"Cannot use Docker image {self.docker_image}. "
                    "Start Docker and pull the task image before launching. "
                    f"{error}",
                ) from None
            await self._control("pull", self.docker_image, timeout=600)
        seed = await self._create(None)
        try:
            await self._control(
                "cp", f"{seed}:{self.workdir}/.", str(self.root),
            )
        finally:
            await self._remove(seed)
        self.container = await self._create(self.root)
        await self._control("start", self.container)
        self.base = await self._control(
            "exec", self.container, "git", "-c",
            f"safe.directory={self.workdir}",
            "rev-parse", "--verify", "HEAD",
        )
        if len(self.base) not in (40, 64) or any(
            char not in "0123456789abcdef" for char in self.base
        ):
            raise self.repository._error(
                "Cannot determine the task's base Git commit.")

    async def _execute(
        self, container: str, arguments: list[str], data: bytes = b"",
        workdir: str | None = None,
        *, section: OutputSection | None = None,
    ) -> ProcessResult:
        if workdir is None:
            workdir = self.workdir
        await self._control("start", container)
        try:
            result = await capture(
                ["docker", "exec", "-i", "--workdir", workdir,
                 container, *arguments],
                self.config.max_execution_time_seconds,
                self.config.max_output_chars, data, section=section,
            )
        except asyncio.CancelledError:
            with CancelScope(shield=True):
                await asyncio.shield(self._control(
                    "kill", container, check=False))
            raise
        if result.timed_out:
            await self._control("kill", container, check=False)
        return result

    async def _remove(self, name: str) -> None:
        workspace = self.containers.get(name)
        if workspace is not None:
            await self._control("kill", name, check=False)
            await self._control("start", name, check=False)
            await self._control(
                "exec", name, "find", self.workdir,
                "-mindepth", "1", "-delete",
                check=False,
            )
        try:
            await self._control("rm", "--force", name)
        except ToolError as error:
            if "no such container" not in str(error).lower():
                raise
        self.containers.pop(name, None)

    async def close(self) -> None:
        try:
            for name in list(self.containers):
                await self._remove(name)
        finally:
            for image in tuple(self.images):
                await self._remove_image(image)
            self.directory.cleanup()

    async def _remove_image(self, image: str) -> None:
        try:
            await self._control("image", "rm", "--force", image)
        except ToolError as error:
            if "no such image" not in str(error).lower():
                raise
        self.images.discard(image)

    async def run_command(
        self, command: str, workdir: str | None = None,
    ) -> str:
        if workdir is None:
            workdir = self.workdir
        if not command.strip() or "\x00" in command:
            raise self.repository._error(
                "Supply a non-empty shell command without null bytes.")
        async with self.lock:
            relative = self.repository._relative(workdir)
            with self.repository._directory(relative):
                directory = str(Path(self.workdir) / relative)
            result = await self._execute(
                self.container, ["/bin/bash", "-c", command],
                workdir=directory,
            )
            return result.model_dump_json()

    async def run_tests(self) -> str:
        if not self.eval_script.strip():
            raise self.repository._error("Task eval_script must not be empty.")
        async with self.lock:
            image = "smith-swe-eval-" + uuid4().hex
            self.images.add(image)
            try:
                await self._control("commit", self.container, image)
                return await self._run_evaluation(image)
            finally:
                with CancelScope(shield=True):
                    await asyncio.shield(self._remove_image(image))

    async def _run_evaluation(self, image: str) -> str:
        with tempfile.TemporaryDirectory(prefix="smith-swe-eval-") as folder:
            workspace = Path(folder).resolve()
            await self._control(
                "cp", f"{self.container}:{self.workdir}/.", str(workspace),
            )
            name = ""
            try:
                name = await self._create(workspace, image)
                arguments = ["/bin/bash", "-s"]
                section = None
                if all(marker in self.eval_script
                       for marker in TEST_OUTPUT_MARKERS):
                    # Bash traces the markers on stderr and tests use stdout.
                    arguments = ["/bin/bash", "-c", "exec /bin/bash -s 2>&1"]
                    section = OutputSection(
                        TEST_OUTPUT_MARKERS, self.config.max_output_chars,
                    )
                result = await self._execute(
                    name, arguments,
                    self.eval_script.encode(),
                    section=section,
                )
                return result.model_dump_json()
            finally:
                if name:
                    with CancelScope(shield=True):
                        await asyncio.shield(self._remove(name))

    async def get_patch(self) -> str:
        async with self.lock:
            root = shlex.quote(self.workdir)
            git = (
                "git -c core.fileMode=false -c "
                f"safe.directory={root} "
            )
            script = (
                "set -e\n"
                "index=$(mktemp /tmp/smith-index.XXXXXX)\n"
                "trap 'rm -f \"$index\" \"$index.lock\"' EXIT\n"
                "export GIT_INDEX_FILE=$index\n"
                f"{git}read-tree {self.base}\n"
                f"{git}add -A -- .\n"
                f"{git}diff --cached --binary --no-ext-diff --no-textconv "
                f"{self.base} --\n"
            )
            result = await self._execute(
                self.container, ["/bin/bash", "-s"], script.encode(),
            )
            if result.exit_code != 0 or result.timed_out or result.truncated:
                raise self.repository._error(
                    ("Patch unavailable; check Git errors and trusted output "
                     "limits. " + result.stderr),
                )
            return result.stdout
