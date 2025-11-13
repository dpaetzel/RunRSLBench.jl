import argparse
import IPython
from mlflow.client import MlflowClient
import re
import subprocess
from collections import defaultdict, Counter
from datetime import datetime


mlf = MlflowClient("http://localhost:5000")


def get_nonslurm_runs(experiment_name):
    """
    Store this in `runs_all` and afterwards do
    ```
    runs_all = get_nonslurm_runs("prestudy")
    [mlf.delete_run(r.info.run_id) for r in runs_all]
    ```
    """
    exp = mlf.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")
    runs_all = mlf.search_runs(
        experiment_ids=[exp.experiment_id],
    )
    regex = re.compile(r"\d+\_\d+")
    return list(filter(lambda r: not re.fullmatch(regex, r.info.run_name), runs_all))


def mark_all_runs_as_prestudy(experiment_name):
    exp = mlf.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")
    # This loop is required due to MLflow's pagination.
    page_token = None
    while True:
        print("page_token:", page_token)
        runs = mlf.search_runs(
            experiment_ids=[exp.experiment_id],
            page_token=page_token,
        )
        print("run count:", len(runs))
        for run in runs:
            if "prestudy" not in run.data.tags:
                print(f"marking run with name {run.info.run_name} as prestudy …")
                run_id = run.info.run_id
                mlf.set_tag(run_id, "prestudy", "true")

        if hasattr(runs, "token") and runs.token:
            page_token = runs.token
        else:
            break


def mark_untagged_runs_as_pending(experiment_name):
    """
    Since we cannot search for absence of tags, we mark all runs without the
    `status` tag as `pending`.
    """
    exp = mlf.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")
    # This loop is required due to MLflow's pagination.
    page_token = None
    while True:
        print("page_token:", page_token)
        runs = mlf.search_runs(
            experiment_ids=[exp.experiment_id],
            page_token=page_token,
        )
        print("run count:", len(runs))
        for run in runs:
            if "status" not in run.data.tags:
                print(f"marking run with name {run.info.run_name} as pending …")
                run_id = run.info.run_id
                mlf.set_tag(run_id, "status", "pending")

        if hasattr(runs, "token") and runs.token:
            page_token = runs.token
        else:
            break


def get_pending_runs(experiment_name, nloops_max=100):
    """
    for run in out:
        print(run.info)
        # mlf.delete_run(run.info.run_id)
    [r.info.run_name for r in out if not any([r.info.run_name.startswith(str(n)) for n in [733730, 733826, 733827, 733828, 733908]])]
    """
    exp = mlf.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")
    # Due to MLflow's pagination, the following does not return all runs (but
    # only up to max_results many).
    # out = mlf.search_runs(
    #     experiment_ids=[exp.experiment_id],
    #     max_results=1000,
    # )
    page_token = None
    out = []
    nloops = 0
    while True and nloops < nloops_max:
        print("page_token:", page_token)
        runs = mlf.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string='tags.status = "pending"',
            page_token=page_token,
            # max_results=1000,
        )
        out.extend(runs)
        print("#runs:", len(runs))
        if hasattr(runs, "token") and runs.token:
            page_token = runs.token
        else:
            break
        nloops += 1
    print(f"Number of runs pending tagging: {len(out)}")
    return out


def mark_pending_runs_broken(experiment_name, nloops_max=100):
    runs = get_pending_runs(experiment_name, nloops_max)
    for run in runs:
        print(run)

        choice = input("Wanna mark as broken?").strip()
        if choice == "y":
            reason = input("Reason? [unfinished]")
            if not reason:
                reason = "unfinished"
                run_id = run.info.run_id
                mlf.set_tag(run_id, "status", "broken")
                # Always update the annotated at time.
                mlf.set_tag(
                    run_id, "annotated_at", datetime.now().isoformat(timespec="seconds")
                )
                mlf.set_tag(run_id, "reason", reason)
        elif choice == "n":
            print("Skipping …")
        else:
            print("Invalid input")


def get_runs(experiment_name, jobid, task=None, nloops_max=100):
    if task is not None:
        searchstring = f"{jobid}\\_{task}"
    else:
        searchstring = f"{jobid}\\_%"
    exp = mlf.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")

    # Due to MLflow's pagination, the following does not return all runs (but
    # only up to max_results many).
    # out = mlf.search_runs(
    #     experiment_ids=[exp.experiment_id],
    #     filter_string=f'run_name LIKE "{searchstring}"',
    # )
    page_token = None
    out = []
    nloops = 0
    while True and nloops < nloops_max:
        print("page_token:", page_token)
        runs = mlf.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string=f'run_name LIKE "{searchstring}"',
            page_token=page_token,
        )
        out.extend(runs)
        print("#runs:", len(runs))
        if hasattr(runs, "token") and runs.token:
            page_token = runs.token
        else:
            break
        nloops += 1
    if nloops >= nloops_max:
        print("WARN: Aborted due to max loops reached in get_runs!")
    return out


def check_conflicts(runs, status):
    conflicts = []
    for run in runs:
        existing_status = run.data.tags.get("status")
        if (
            existing_status
            and existing_status != status
            and existing_status != "pending"
        ):
            conflicts.append(
                (
                    run.info.run_id,
                    run.data.tags.get("mlflow.runName"),
                    existing_status,
                    run.data.tags.get("reason"),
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

    for run in runs:
        run_id = run.info.run_id
        changed = False

        if status == "usable" and run.info.status != "FINISHED":
            print(
                f"Skipping unfinished run {run.info.run_id} "
                f"named {run.info.run_name}."
            )
            continue

        # Only write status if it's not already set as requested (writing stuff
        # is expensive).
        if run.data.tags.get("status") != status:
            mlf.set_tag(run_id, "status", status)
            # Always update the annotated at time.
            mlf.set_tag(
                run_id, "annotated_at", datetime.now().isoformat(timespec="seconds")
            )
            changed = True

        # Only write reason if it's not already set as requested (writing stuff
        # is expensive).
        if reason and run.data.tags.get("reason") != reason:
            mlf.set_tag(run_id, "reason", reason)
            # If annotated_at was already updated, do not update it again.
            if not changed:
                mlf.set_tag(
                    run_id, "annotated_at", datetime.now().isoformat(timespec="seconds")
                )

        print(
            f"Annotated run {run_id} ({run.data.tags.get('mlflow.runName')}) "
            f"with status={status}, reason={reason}"
        )


def collect_usable_git_commits(experiment_name):
    exp = mlf.get_experiment_by_name(experiment_name)
    if exp is None:
        raise ValueError(f"Experiment '{experiment_name}' not found")

    runs = mlf.search_runs([exp.experiment_id], filter_string="tags.status = 'usable'")
    commit_to_runs = defaultdict(list)
    for run in runs:
        commit = run.data.tags.get("git_commit")
        if commit:
            commit_to_runs[commit].append(run.info.run_id)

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

"""
The "status" tag may take on these values:
- "usable" for runs that can be included in the eval
  - "reason" fields of these do not matter.
  - May have a "supersedes" → "JobID" field
- "broken" for runs that I can't use
  - "reason" fields give a reason
  - May have a "supersededby" → "JobID" field
"""
