import os
from contextlib import nullcontext

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from earthml.logging import (
    configure_logging,
    logging_scope,
    get_execution_id,
    link_job_log,
)

from earthml.experiments import (
    LOG_EXTERNAL_LOGGERS,
    infer_standard_setting,
    experiment_task_groups,
    select_task_group,
)

from selection import (
    CONFIG,
    MACHINE,
    TEST_SETTINGS,
    get_selection,
)

from machines.profile import match_saved_settings
from utils.task_planning import report_task_groups

# =====================
# Main
# =====================

def main() -> None:
    logger = configure_logging()

    list_groups = os.environ.get("MLBC_LIST_TASK_GROUPS") == "1"

    root, candidates = get_selection()
    log_dir = root / "logs"

    scope = (
        nullcontext()
        if list_groups
        else logging_scope(
            logger,
            log_dir,
            name="test_application",
            cumulative=False,
            capture_streams=True,
            external_loggers=LOG_EXTERNAL_LOGGERS,
        )
    )

    with scope:
        if not list_groups:
            logger.info("Machine profile: %s", MACHINE.name)
            logger.info("Execution: %s", get_execution_id())

            job_log = link_job_log(log_dir)
            if job_log is not None:
                logger.info("Job log: %s", job_log)

        groups = experiment_task_groups(
            candidates,
            CONFIG.PARALLEL_BY,
        )

        if list_groups:
            report_task_groups(
                logger,
                root,
                groups,
                CONFIG.PARALLEL_BY,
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
            s = match_saved_settings(s)

            infer_standard_setting(
                s,
                options=TEST_SETTINGS,
                consolidate=False,
                task_keys=task_keys,
            )


if __name__ == "__main__":
    main()
