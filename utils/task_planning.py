import hashlib
import json
import os
from pathlib import Path

from earthml import ParallelDimension
from machines.profile import MachineProfile


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()


def task_plan_signatures(groups) -> tuple[str, str]:
    """Return ordered group assignment and grouping-independent task digests"""
    configs = {}
    assignments = []
    all_tasks = []

    for group in groups:
        tasks = []
        for task in group.tasks:
            s = task.settings
            path = str(s.exp_dir.resolve())
            if path not in configs:
                configs[path] = _digest(s.config_dict())
            identity = (path, configs[path], task.spec.name, task.member)
            tasks.append(_digest(identity))

        tasks.sort()
        assignments.append((group.index, tasks))
        all_tasks.extend(tasks)

    return _digest(assignments), _digest(sorted(all_tasks))


def report_task_groups(
    logger,
    root: Path,
    groups,
    parallel_by: tuple[ParallelDimension, ...],
    *,
    machine: MachineProfile,
) -> None:
    """Report the resolved task plan for local and LSF planning"""
    logger.info("Machine profile: %s", machine.name)
    logger.info("Campaign: %s", root.name)
    logger.info("Parallel dimensions: %s", parallel_by)

    for group in groups:
        logger.info(
            "Group %d: %s (%d tasks)",
            group.index,
            group.key,
            len(group.tasks),
        )

        for task in group.tasks:
            logger.info(
                "  %s / %s / member=%s",
                task.settings.output_name,
                task.spec.name,
                task.member,
            )

    logger.info("Total groups: %d", len(groups))

    if os.environ.get("MLBC_SUBMIT_PLAN") == "1":
        assignments, tasks = task_plan_signatures(groups)

        print(
            f"MLBC_PLAN\t{machine.name}\t{root.name}\t{len(groups)}",
            flush=True,
        )
        print(f"MLBC_SIGNATURE\t{assignments}\t{tasks}", flush=True)

def report_selected_group(
    logger,
    root: Path,
    group,
    total_groups: int,
    parallel_by: tuple[ParallelDimension, ...],
    *,
    machine: MachineProfile,
) -> None:
    """Report only the tasks assigned to this execution."""

    logger.info("Machine profile: %s", machine.name)
    logger.info("Campaign: %s", root.name)
    logger.info("Parallel dimensions: %s", parallel_by)

    logger.info(
        "Selected group %d/%d: %s (%d tasks)",
        group.index,
        total_groups,
        group.key,
        len(group.tasks),
    )

    for s, task_keys in group.iter_configurations():
        logger.info(
            "Configuration: %s (%d tasks)",
            s.output_name,
            len(task_keys),
        )

        for name, member in sorted(task_keys, key=repr):
            logger.debug(
                "  Task: %s | member=%s",
                name,
                member,
            )
