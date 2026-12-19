"""insta360-rs equirectangular stitching wrapper with interval trimming and caching."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


def resolve_binary(name: str, fallback_dirs: tuple[Path, ...] = ()) -> str | None:
    """Resolve an executable on PATH or in *fallback_dirs*."""
    found = shutil.which(name)
    if found:
        return found
    for d in fallback_dirs:
        candidate = d / name
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    return None


@dataclass
class Insta360RsStitcher:
    """Wrapper around `insta360-rs export-video` with interval trimming & caching."""

    binary: str = "insta360-rs"
    stabilization: str = "flow-state"
    rolling_shutter: str = "auto"
    stitching_optimization: str = "ai"
    seam_blend: str = "single-band"
    backend: str = "auto"
    audio: str = "copy"
    width: int | None = None
    extra_args: tuple[str, ...] = ()

    def resolve_binary(self) -> str | None:
        return resolve_binary(
            self.binary,
            fallback_dirs=(Path.home() / ".cargo" / "bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")),
        )

    def build_command(
        self,
        source_insv: Path,
        output_equirect: Path,
        start: float | None = None,
        duration: float | None = None,
        binary_path: str | None = None,
        stabilization: str | None = None,
        rolling_shutter: str | None = None,
        stitching_optimization: str | None = None,
        seam_blend: str | None = None,
    ) -> list[str]:
        stab = stabilization if stabilization is not None else self.stabilization
        rs = rolling_shutter if rolling_shutter is not None else ("off" if stab == "off" else self.rolling_shutter)
        seam = stitching_optimization if stitching_optimization is not None else self.stitching_optimization
        blend = seam_blend if seam_blend is not None else self.seam_blend
        cmd = [
            binary_path or self.binary,
            "export-video",
            "--backend",
            self.backend,
            "--audio",
            self.audio,
            "--stabilization",
            stab,
            "--rolling-shutter",
            rs,
            "--stitching-optimization",
            seam,
            "--seam-blend",
            blend,
        ]
        if self.width is not None:
            cmd.extend(["--width", str(self.width)])
        if start is not None:
            cmd.extend(["--start", f"{start:.3f}"])
        if duration is not None:
            cmd.extend(["--duration", f"{duration:.3f}"])
        cmd.extend(self.extra_args)
        cmd.extend([str(source_insv), str(output_equirect)])
        return cmd

    def ensure_stitched(
        self,
        source_insv: Path,
        cache_dir: Path,
        start: float | None = None,
        duration: float | None = None,
        dry_run: bool = False,
    ) -> tuple[Path, list[str] | None, bool]:
        """Return (stitched_path, cmd, fell_back_to_unstabilized)."""
        cache_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"_{start:.2f}_{duration:.2f}" if (start is not None and duration is not None) else ""
        mode_tag = f"_{self.stabilization}_{self.stitching_optimization}_{self.seam_blend}"
        if self.width is not None:
            mode_tag += f"_w{self.width}"
        cached = cache_dir / f"{source_insv.stem}{suffix}{mode_tag}_equirect.mp4"
        fallback_marker = Path(f"{cached}.unstabilized")
        if cached.exists():
            return cached, None, fallback_marker.exists()
        if not dry_run:
            Path(f"{cached}.insta360-rs-part").unlink(missing_ok=True)

        resolved = self.resolve_binary()
        if not dry_run and resolved is None:
            raise RuntimeError(
                f"`{self.binary}` not found on PATH or ~/.cargo/bin. "
                "See README.md for installation instructions "
                f"(or place a pre-stitched equirectangular file at `{cached}`)."
            )

        cmd = self.build_command(
            source_insv,
            cached,
            start=start,
            duration=duration,
            binary_path=resolved or self.binary,
        )
        if dry_run:
            return cached, cmd, False

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err_text = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if self.stitching_optimization == "ai" and "ai-stitching" in err_text:
                Path(f"{cached}.insta360-rs-part").unlink(missing_ok=True)
                cmd = self.build_command(
                    source_insv,
                    cached,
                    start=start,
                    duration=duration,
                    binary_path=resolved or self.binary,
                    stitching_optimization="optical-flow",
                )
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0:
                    return cached, cmd, False
                err_text = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if self.stabilization != "off" and (
                "no qualified raw IMU profile" in err_text
                or "cannot initialize gravity" in err_text
                or "gravity" in err_text.lower()
            ):
                Path(f"{cached}.insta360-rs-part").unlink(missing_ok=True)
                fallback_cmd = self.build_command(
                    source_insv,
                    cached,
                    start=start,
                    duration=duration,
                    binary_path=resolved or self.binary,
                    stabilization="off",
                    rolling_shutter="off",
                )
                subprocess.run(fallback_cmd, check=True)
                fallback_marker.write_text("1", encoding="utf-8")
                return cached, fallback_cmd, True
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr)
        return cached, cmd, False
