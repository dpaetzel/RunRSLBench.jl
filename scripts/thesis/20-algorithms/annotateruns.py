import argparse
import IPython
import mlflow
import re
import subprocess
from collections import defaultdict, Counter
from datetime import datetime


mlflow.set_tracking_uri("http://localhost:5000")


def get_runs(experiment_name, jobid, task=None):
    if task is not None:
        searchstring = f"{jobid}_{task}"
    else:
        searchstring = f"{jobid}_%"
    return mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string=f'run_name LIKE "{searchstring}"',
    )


def check_conflicts(runs, status):
    conflicts = []
    for _, run in runs.iterrows():
        existing_status = run.get("tags.status")
        if existing_status and existing_status != status:
            conflicts.append(
                (
                    run["run_id"],
                    run["tags.mlflow.runName"],
                    existing_status,
                    run.get("tags.reason"),
                )
            )

    if conflicts:
        print("The following runs already have a different status tag:")
        counter = Counter((s for _, _, s, _ in conflicts))
        for s, count in counter.items():
            print(f"  {count} run(s) already tagged as {s}")
        for run_id, run_name, s, r in conflicts:
            print(f"    {run_id} ({run_name}): status={s}, reason={r}")
        resp = (
            input(f"Proceed to overwrite all with status={status}? [y/N] ")
            .strip()
            .lower()
        )
        if resp != "y":
            print("Aborting annotation.")
            return False
        else:
            return True
    else:
        return True


def annotate_runs(experiment_name, status, jobid, task=None, reason=None):
    runs = get_runs(experiment_name, jobid, task)

    if not check_conflicts(runs, status):
        return

    for _, run in runs.iterrows():
        run_id = run["run_id"]
        with mlflow.start_run(run_id=run_id):
            mlflow.set_tag("status", status)
            mlflow.set_tag("annotated_at", datetime.now().isoformat(timespec="seconds"))
            if reason:
                mlflow.set_tag("reason", reason)

        print(
            f"Annotated run {run_id} ({run['tags.mlflow.runName']}) with status={status}, reason={reason}"
        )


def collect_usable_git_commits():
    runs = mlflow.search_runs(
        experiment_names=[experiment_name], filter_string="tags.status = 'usable'"
    )
    commit_to_runs = defaultdict(list)
    for _, run in runs.iterrows():
        commit = run.get("tags.git_commit")
        if commit:
            commit_to_runs[commit].append(run["run_id"])

    for commit, run_ids in commit_to_runs.items():
        print(f"\n=== Runs from commit {commit[:7]} ===")
        try:
            log = subprocess.check_output(
                [
                    "git",
                    "log",
                    f"{commit}..HEAD",
                    "--pretty=format:%h %ad %s",
                    "--date=short",
                ],
                text=True,
            )
            print(log if log.strip() else "(No newer commits)\n")
        except subprocess.CalledProcessError:
            print("(Git error: commit not found?)\n")


# For now, let's not worry about arg parsing but just drop me into an
# interactive shell.
IPython.embed(banner1="")

# annotate_runs("prestudy", "usable", "732045")
# annotate_runs("prestudy", "test", "732217", task="17", reason="uiae")
# annotate_runs("prestudy", "test", "732217", reason="uiae")
# mark these as aborted
# MGA,sl-xs-ml,732057
# MGA,sl-xs-mh,732058
# MGA,sl-xc-ml,732059
# MGA,sl-xc-mh,732060
# MGA,sl-x0-ml,732061
# MGA,sl-x0-mh,732062
# MGA,st-xs-ml,732063
# MGA,st-xs-mh,732064
# MGA,st-xc-ml,732065
# MGA,st-xc-mh,732066
# MGA,st-x0-ml,732067
# MGA,st-x0-mh,732068

"""
The "status" tag may take on these values:
- "usable" for runs that can be included in the eval
  - "reason" fields of these do not matter.
  - May have a "supersedes" → "JobID" field
- "broken" for runs that I can't use
  - "reason" fields give a reason
  - May have a "supersededby" → "JobID" field
"""
