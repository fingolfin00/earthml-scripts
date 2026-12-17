
import os
from pathlib import Path

from earthml import ParallelDimension

from machines.profile import MachineProfile


def report_task_groups(
    logger,
    root: Path,
    groups,
    parallel_by: tuple[ParallelDimension, ...],
    *,
    machine: MachineProfile,
) -> None:
    """Report the resolved task plan for local and LSF planning."""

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

    # Machine-readable record consumed by submit.sh
    if os.environ.get("MLBC_SUBMIT_PLAN") == "1":
        print(
            f"MLBC_PLAN\t{machine.name}\t"
            f"{root.name}\t{len(groups)}",
            flush=True,
        )
