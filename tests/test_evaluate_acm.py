import json
from pathlib import Path


def test_acm_runs_cover_all_five_directions():
    from omniret.evaluate_acm import ACM_RUNS

    assert [run.name for run in ACM_RUNS] == ["A,T->A", "A->I", "I->A", "A->V", "V->A"]


def test_run_all_writes_summary_from_results(monkeypatch, tmp_path):
    import omniret.evaluate_acm as acm

    commands = []

    def fake_run(command, check):
        commands.append(command)
        output = Path(command[command.index("--output-dir") + 1])
        output.mkdir(parents=True)
        name = command[command.index("--direction") + 1] if "--direction" in command else "A,T->A"
        (output / "results.json").write_text(json.dumps({"task": name, "metrics": {"recall@1": 0.1}}))

    monkeypatch.setattr(acm.subprocess, "run", fake_run)

    summary = acm.run_all(
        checkpoint="chuonghm/OmniRet",
        output_dir=tmp_path,
        data_root=tmp_path / "data",
        media_root=tmp_path / "data/ACM/media",
        gpus=2,
        batch_size=8,
        ks="1,5,10",
        torchrun="torchrun",
    )

    assert len(commands) == 5
    assert list(summary) == ["A,T->A", "A->I", "I->A", "A->V", "V->A"]
    assert json.loads((tmp_path / "summary.json").read_text()) == summary


def test_shell_wrapper_forwards_gpu_environment():
    script = (Path(__file__).resolve().parents[1] / "scripts" / "evaluate_acm.sh").read_text()

    assert 'ARGS=(--gpus "$GPUS" "$@")' in script
