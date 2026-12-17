
import os
from contextlib import nullcontext

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from earthml import (
    ExecutionSettings,
    experiment_task_groups,
    select_task_group,
    LOG_EXTERNAL_LOGGERS,
    train,
)

from earthml.logging import (
    get_execution_id,
    logging_scope,
    configure_logging,
    link_job_log,
)

from selection import (
    MACHINE,
    PARALLEL_BY,
    get_selection,
)

from machines.profile import match_saved_settings
from utils.task_planning import report_task_groups

# ==========================================================
# Training configuration
# ==========================================================

EXECUTION = ExecutionSettings(
    torch_workers=MACHINE.torch_workers,
    force_retrain=False,
    dry_run=False,
    deterministic=False,
    cudnn_benchmark=MACHINE.cudnn_benchmark,
    channels_last=False,
    profiling_mode="off",
    log_every_n_steps=1,
    debug_month_sampler=False,
)


def main() -> None:
    logger = configure_logging()

    list_groups = os.environ.get("MLBC_LIST_TASK_GROUPS") == "1"
    planning_only = list_groups or EXECUTION.dry_run

    root, candidates = get_selection()
    application_log_dir = root / "logs"

    scope = (
        nullcontext()
        if planning_only
        else logging_scope(
            logger,
            application_log_dir,
            name="application",
            cumulative=False,
            capture_streams=True,
            external_loggers=LOG_EXTERNAL_LOGGERS,
        )
    )

    with scope:
        if not planning_only:
            logger.info("Machine profile: %s", MACHINE.name)
            logger.info("Execution: %s", get_execution_id())

            job_log = link_job_log(application_log_dir)
            if job_log is not None:
                logger.info("Job log: %s", job_log)

        groups = experiment_task_groups(
            candidates,
            PARALLEL_BY,
        )

        if list_groups:
            report_task_groups(
                logger,
                root,
                groups,
                PARALLEL_BY,
                machine=MACHINE,
            )
            return

        raw_index = os.environ.get("MLBC_TASK_GROUP")

        group = select_task_group(
            groups,
            int(raw_index) if raw_index is not None else None,
        )

        logger.info(
            "Selected group %d/%d: %s (%d tasks)",
            group.index,
            len(groups),
            group.key,
            len(group.tasks),
        )

        for s, task_keys in group.iter_configurations():
            if s.config_path.is_file():
                s = match_saved_settings(s)

            train(
                s,
                execution=EXECUTION,
                task_keys=task_keys,
            )


if __name__ == "__main__":
    main()
