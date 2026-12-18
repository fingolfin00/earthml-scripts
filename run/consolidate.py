import os
from contextlib import nullcontext

from earthml.logging import (
    configure_logging,
    logging_scope,
    get_execution_id,
)
from earthml.experiments import (
    LOG_EXTERNAL_LOGGERS,
    consolidate_setting,
    experiment_task_groups,
    select_task_group,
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

    root, candidates = get_selection(
        verbose=list_groups,
    )

    log_dir = root / "logs"

    if set(CONFIG.CONSOLIDATE_PARALLEL_BY) - {"configuration", "variable", "region"}:
        raise ValueError(
            "Consolidation requires complete configurations. "
            "Only configuration, variable and region parallelization is supported."
        )

    scope = (
        nullcontext()
        if list_groups
        else logging_scope(
            logger,
            log_dir,
            name="consolidate_application",
            external_loggers=LOG_EXTERNAL_LOGGERS,
        )
    )

    with scope:
        if not list_groups:
            logger.info("Execution: %s", get_execution_id())

        groups = experiment_task_groups(
            candidates,
            CONFIG.CONSOLIDATE_PARALLEL_BY,
        )

        if list_groups:
            report_task_groups(
                logger,
                root,
                groups,
                CONFIG.CONSOLIDATE_PARALLEL_BY,
                machine=MACHINE,
                stage="consolidate",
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
            CONFIG.CONSOLIDATE_PARALLEL_BY,
            machine=MACHINE,
        )

        for s, _ in group.iter_configurations():
            s = match_saved_settings(s)

            consolidate_setting(
                s,
                options=TEST_SETTINGS,
            )


if __name__ == "__main__":
    main()
