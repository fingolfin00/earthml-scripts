
import os
from contextlib import nullcontext

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from earthml import (
    experiment_task_groups,
    select_task_group,
    LOG_EXTERNAL_LOGGERS,
    train,
)
from earthml.logging import (
    get_execution_id,
    logging_scope,
    configure_logging,
)

from selection import (
    CONFIG,
    MACHINE,
    TRAIN_SETTINGS,
    TEST_SETTINGS,
    get_selection,
)

from machines.profile import match_saved_settings
from utils.task_planning import (
    report_task_groups,
    report_selected_group,
)

# ==========================================================
# Environment variables
# ==========================================================

# MLBC_TASK_GROUP       One-based task group index (optional)
# MLBC_LIST_TASK_GROUPS Set to 1 to report the task plan without execution
# MLBC_SUBMIT_PLAN      Set to 1 to include machine-readable plan signatures
# MLBC_WORKFLOW         Workflow mode used during submission planning

# =====================
# Main
# =====================

def main() -> None:
    list_groups = os.environ.get("MLBC_LIST_TASK_GROUPS") == "1"

    logger = configure_logging(
        mode="batch" if list_groups else CONFIG.LOGGING_MODE,
        diagnostics=() if list_groups else CONFIG.DIAGNOSTICS,
    )

    planning_only = list_groups or TRAIN_SETTINGS.dry_run

    root, candidates = get_selection(
        verbose=list_groups,
    )

    application_log_dir = root / "logs"

    scope = (
        nullcontext()
        if planning_only
        else logging_scope(
            logger,
            application_log_dir,
            name="application",
            external_loggers=LOG_EXTERNAL_LOGGERS,
        )
    )

    with scope:
        if not planning_only:
            logger.info("Execution: %s", get_execution_id())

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
                stage="train",
                execution=TRAIN_SETTINGS,
                options=TEST_SETTINGS,
            )
            return

        raw_index = os.environ.get("MLBC_TASK_GROUP")

        group = select_task_group(
            groups,
            int(raw_index) if raw_index is not None else None,
        )

        report_selected_group(
            logger,
            root,
            group,
            len(groups),
            CONFIG.PARALLEL_BY,
            machine=MACHINE,
        )

        for s, task_keys in group.iter_configurations():
            if s.config_path.is_file():
                s = match_saved_settings(s)

            train(
                s,
                execution=TRAIN_SETTINGS,
                task_keys=task_keys,
            )


if __name__ == "__main__":
    main()
