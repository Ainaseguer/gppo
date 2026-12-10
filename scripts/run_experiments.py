"""Run the configured research experiments serially, with local logs and status.

Usage: .venv/bin/python scripts/run_experiments.py --run-id local_20261208
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ["Humanoid-v5", "Walker2d-v5", "Ant-v5", "HalfCheetah-v5", "Hopper-v5"]


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    output = ROOT / "outputs" / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "status.json"
    if status_path.exists():
        parser.error(f"Run already exists: {status_path}. Use a new --run-id.")

    environment = dict(os.environ)
    environment.update(
        PATH=str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", ""),
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
        MPLBACKEND="Agg", WANDB_MODE="disabled", PYTHONUNBUFFERED="1",
        HYDRA_FULL_ERROR="1",
    )
    jobs = []
    notebook_dir = ROOT / "results" / args.run_id / "notebook"
    notebook_dir.mkdir(parents=True, exist_ok=True)
    notebook = notebook_dir / "duelgp.ipynb"
    shutil.copyfile(ROOT / "notebooks" / notebook.name, notebook)
    jobs.append({"name": "dual_gp_notebook", "command": [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
        str(notebook), "--inplace", "--ExecutePreprocessor.timeout=600",
    ]})

    benchmarks = [(env, prefix + "_" + env) for env in ENVIRONMENTS
                  for prefix in ("gppo", "sb_ppo")]
    benchmarks.append(("Walker2d-v5", "ppo_walker2d"))
    for env, agent in benchmarks:
        common = [sys.executable, "-u", "-m", "gppo.main",
                  f"agent={agent}", f"environment={env}", "n_envs=8", "num_runs=1",
                  "num_episodes=15000", f"exp_id={args.run_id}", "wandb.use_wandb=false"]
        train_name = f"train_{agent}"
        jobs.append({"name": train_name, "command": common + [
            "mode=train", f"hydra.run.dir={output / train_name}"]})
        eval_name = f"eval_{agent}"
        jobs.append({"name": eval_name, "requires": train_name, "command": common + [
            "mode=eval", "mode.load_run_id=0", "mode.eval_runs=1",
            "mode.eval_episodes=100", "mode.adjust_env=true", "early_stopping.enable=false",
            f"hydra.run.dir={output / eval_name}"]})

    # Architecture choices 3-5 have policy heads with 17 outputs (Humanoid).
    jobs.append({"name": "hpo_gppo_Humanoid-v5", "command": [
        sys.executable, "-u", "-m", "gppo.main", "mode=hpo_gppo",
        "agent=gppo_Humanoid-v5", "environment=Humanoid-v5", "n_envs=8",
        "mode.hpo.n_trials=25", f"exp_id={args.run_id}_hpo", "wandb.use_wandb=false",
        f"hydra.run.dir={output / 'hpo_gppo_Humanoid-v5'}",
    ]})
    state = {"run_id": args.run_id, "pid": os.getpid(), "started": now(),
             "status": "running", "jobs": jobs}
    for job in jobs:
        job["status"] = "queued"

    def save():
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(status_path)

    save()
    try:
        for job in jobs:
            dependency = job.get("requires")
            if dependency and next(j for j in jobs if j["name"] == dependency)["status"] != "completed":
                job["status"] = "skipped"
                save()
                continue
            if shutil.disk_usage(ROOT).free < 300 * 1024**2:
                raise RuntimeError("Less than 300 MiB disk space remains; stopping the queue.")
            job.update(status="running", started=now())
            print(f"{now()} Starting {job['name']}", flush=True)
            save()
            log_path = output / (job["name"] + ".log")
            job["log"] = str(log_path)
            with log_path.open("w") as log:
                with subprocess.Popen(job["command"], cwd=ROOT, env=environment,
                                      stdout=log, stderr=subprocess.STDOUT) as process:
                    job["pid"] = process.pid
                    save()
                    code = process.wait()
            job.update(status="completed" if code == 0 else "failed", exit_code=code, ended=now())
            save()
            print(f"{now()} {job['name']}: {job['status']}", flush=True)
        state["status"] = "completed" if all(j["status"] == "completed" for j in jobs) else "finished_with_failures"
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=str(error))
        raise
    finally:
        state["updated"] = now()
        save()


if __name__ == "__main__":
    main()
