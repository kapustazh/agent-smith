import asyncio
import codecs
import os
import re
import signal
from typing import Any

from anyio import CancelScope
from pydantic import BaseModel


FAILURE_MARKER = "[FAIL]"


class ProcessResult(BaseModel):
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    truncated: bool = False


def kill_process_group(process: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def start_process(
    *arguments: str, **options: Any,
) -> asyncio.subprocess.Process:
    options["start_new_session"] = True
    creation = asyncio.create_task(asyncio.create_subprocess_exec(
        *arguments, **options))
    try:
        with CancelScope(shield=True):
            process = await asyncio.shield(creation)
        return process
    except asyncio.CancelledError:
        with CancelScope(shield=True):
            process = await creation
            kill_process_group(process)
            await process.communicate()
        raise


class OutputSection:
    def __init__(self, markers: tuple[str, str], limit: int) -> None:
        self.start, self.end = markers
        self.start_line = self._marker_line(self.start)
        self.end_line = self._marker_line(self.end)
        self.overlap = max(map(len, markers)) + len("\n+ : ''\r")
        self.pending = "\n"
        self.parts: list[str] = []
        self.remaining = limit
        self.started = False
        self.complete = False
        self.truncated = False
        self.tail_limit = min(4096, max(1, limit // 4))
        self.tail = ""
        self.tail_truncated = False
        self.failed = False
        self.failure_overlap = ""

    @staticmethod
    def _marker_line(marker: str) -> re.Pattern[str]:
        literal = re.escape(marker)
        return re.compile(rf"\n\+ : '{literal}'\r?(?=\n)")

    def _append(self, text: str) -> None:
        accepted = text[:self.remaining]
        if accepted:
            self.parts.append(accepted)
        self.remaining -= len(accepted)
        self.truncated |= len(accepted) < len(text)

    def save_tail(self, text: str) -> None:
        tail = self.tail + text
        self.tail_truncated |= len(tail) > self.tail_limit
        self.tail = tail[-self.tail_limit:]

    def read(self, text: str, *, final: bool = False) -> None:
        if not self.failed:
            window = self.failure_overlap + text
            self.failed = FAILURE_MARKER in window
            self.failure_overlap = window[-(len(FAILURE_MARKER) - 1):]
        if self.complete:
            self.save_tail(text)
            return
        buffer = self.pending + text
        if final and not buffer.endswith("\n"):
            buffer += "\n"
        if not self.started:
            start = self.start_line.search(buffer)
            if start is None:
                self.pending = buffer[-self.overlap:]
                return
            self.started = True
            self._append(self.start)
            buffer = buffer[start.end():]

        end = self.end_line.search(buffer)
        if end is not None:
            self._append(buffer[:end.start()])
            self._append(f"\n{self.end}\n")
            self.complete = True
            self.pending = ""
            self.save_tail(buffer[end.end() + 1:])
            return

        cutoff = max(0, len(buffer) - self.overlap)
        self._append(buffer[:cutoff])
        self.pending = buffer[cutoff:]


class ProcessCapture:
    def __init__(self, process: asyncio.subprocess.Process,
                 limit: int, section: OutputSection | None = None) -> None:
        self.process = process
        self.limit = limit
        self.remaining = limit
        self.outputs: list[list[str]] = [[], []]
        self.result = ProcessResult()
        self.section = section

    async def read(self, stream: asyncio.StreamReader, index: int) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while True:
            chunk = await stream.read(4096)
            text = decoder.decode(chunk, final=not chunk)
            if index == 0 and self.section is not None:
                self.section.read(text, final=not chunk)
            accepted = text[:self.remaining]
            if accepted:
                self.outputs[index].append(accepted)
            self.remaining -= len(accepted)
            self.result.truncated |= len(text) > len(accepted)
            if not chunk:
                break

    async def write(self, data: bytes) -> None:
        writer = self.process.stdin
        assert writer is not None
        try:
            writer.write(data)
            await writer.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            writer.close()

    async def run(self, timeout: float, data: bytes) -> ProcessResult:
        process = self.process
        assert process.stdout is not None and process.stderr is not None
        tasks = [asyncio.create_task(self.read(process.stdout, 0)),
                 asyncio.create_task(self.read(process.stderr, 1)),
                 asyncio.create_task(self.write(data))]
        work = asyncio.gather(process.wait(), *tasks)
        try:
            await asyncio.wait_for(asyncio.shield(work), timeout)
            self.result.exit_code = process.returncode
        except TimeoutError:
            self.result.timed_out = True
        finally:
            with CancelScope(shield=True):
                kill_process_group(process)
                if process.returncode is None:
                    await process.wait()
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await asyncio.gather(work, return_exceptions=True)
        return self.finish()

    def finish(self) -> ProcessResult:
        result = self.result
        result.stdout, result.stderr = (
            "".join(parts) for parts in self.outputs)
        keep_tail = False
        if self.section is not None and self.section.complete:
            result.stdout = "".join(self.section.parts)
            result.truncated = self.section.truncated
            keep_tail = result.timed_out or result.exit_code != 0
            if keep_tail:
                self.section.save_tail(result.stderr)
                result.stderr = self.section.tail
                result.truncated |= self.section.tail_truncated
            else:
                result.stderr = ""
        if self.section is not None and self.section.failed:
            # The agent checks this marker even if the script exits zero.
            result.stdout = f"{FAILURE_MARKER}\n{result.stdout}"
        notices = []
        if result.timed_out:
            notices.append("Execution timed out.")
        if result.truncated:
            notices.append("Output truncated.")
        if result.exit_code == 137:
            notices.append("Exit 137; check the memory limit.")
        notice = "\n[" + " ".join(notices) + "]" if notices else ""
        if (len(result.stdout) + len(result.stderr) >
                max(0, self.limit - len(notice)) and not result.truncated):
            result.truncated = True
            notices.append("Output truncated.")
            notice = "\n[" + " ".join(notices) + "]"
        if notice:
            room = max(0, self.limit - len(notice))
            if keep_tail:
                result.stderr = result.stderr[-room:] if room else ""
                result.stdout = result.stdout[:room - len(result.stderr)]
            else:
                result.stdout = result.stdout[:room]
                result.stderr = result.stderr[:room - len(result.stdout)]
            result.stderr += notice[:self.limit]
        return result


async def capture(
    arguments: list[str], timeout: float, limit: int, data: bytes = b"",
    cwd: str | None = None, *, section: OutputSection | None = None,
) -> ProcessResult:
    options: dict[str, Any] = {
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if cwd is not None:
        options["cwd"] = cwd
    process = await start_process(*arguments, **options)
    return await ProcessCapture(process, limit, section).run(timeout, data)
