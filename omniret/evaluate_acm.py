from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AcmRun:
    name: str
    slug: str
    arguments: tuple[str, ...]


ACM_RUNS = (
    AcmRun("A,T->A", "at2a", ("--task", "composed-audio")),
    AcmRun("A->I", "a-to-i", ("--task", "audio-visual", "--direction", "A->I")),
    AcmRun("I->A", "i-to-a", ("--task", "audio-visual", "--direction", "I->A")),
    AcmRun("A->V", "a-to-v", ("--task", "audio-visual", "--direction", "A->V")),
    AcmRun("V->A", "v-to-a", ("--task", "audio-visual", "--direction", "V->A")),
)


def run_all(
    checkpoint: str,
    output_dir: str | Path,
    data_root: str | Path,
    media_root: str | Path,
    gpus: int,
    batch_size: int,
    ks: str,
    torchrun: str,
) -> dict[str, dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for run in ACM_RUNS:
        run_output = output_dir / run.slug
        command = [
            torchrun,
            "--standalone",
            f"--nproc_per_node={gpus}",
            "-m",
            "omniret.evaluate",
            "--checkpoint",
            str(checkpoint),
            "--data-root",
            str(data_root),
            "--media-root",
            str(media_root),
            "--batch-size",
            str(batch_size),
            "--ks",
            ks,
            "--output-dir",
            str(run_output),
            *run.arguments,
        ]
        subprocess.run(command, check=True)
        summary[run.name] = json.loads((run_output / "results.json").read_text())
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OmniRet on all five ACM retrieval tasks.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--media-root", type=Path, default=Path("data/ACM/media"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/acm"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", default="1,5,10")
    args = parser.parse_args()

    adjacent = Path(sys.executable).with_name("torchrun")
    torchrun = str(adjacent) if adjacent.is_file() else shutil.which("torchrun")
    if not torchrun:
        raise SystemExit("torchrun is unavailable. Run: bash scripts/setup_env.sh")
    run_all(
        checkpoint=args.checkpoint,
        output_dir=args.output_dir,
        data_root=args.data_root,
        media_root=args.media_root,
        gpus=args.gpus,
        batch_size=args.batch_size,
        ks=args.ks,
        torchrun=torchrun,
    )


if __name__ == "__main__":
    main()
