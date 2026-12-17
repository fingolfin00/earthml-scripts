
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
    InferenceSettings,
    infer_standard_setting,
    consolidate_setting,
    experiment_task_groups,
    select_task_group,
)

from selection import (
    MACHINE,
    PARALLEL_BY,
    get_selection,
)

from machines.profile import match_saved_settings
from utils.task_planning import report_task_groups


# ==========================================================
# Testing configuration
# ==========================================================

STANDARD_INFERENCE = InferenceSettings(
    weights="best",
    force_inference=False,
    save_normalized_fields=False,
    torch_workers=MACHINE.torch_workers,
    deterministic=False,
    cudnn_benchmark=False,
    channels_last=False,
    log_monthly=False,
)

CONSOLIDATE_ONLY = False
CONSOLIDATE_AFTER_INFERENCE = True


def main() -> None:
    logger = configure_logging()

    root, candidates = get_selection()
    log_dir = root / "logs"

    raw_index = os.environ.get("MLBC_TASK_GROUP")
    list_groups = os.environ.get("MLBC_LIST_TASK_GROUPS") == "1"

    # Scheduler overrides
    stage = os.environ.get("MLBC_STAGE")

    consolidate_only = CONSOLIDATE_ONLY
    consolidate_after = CONSOLIDATE_AFTER_INFERENCE

    if stage in {"test", "infer"}:
        consolidate_only = False
        consolidate_after = False

    elif stage == "consolidate":
        consolidate_only = True
        consolidate_after = False

    elif stage is not None:
        raise ValueError(f"Unsupported testing stage: {stage!r}")

    if consolidate_only and raw_index is not None:
        raise ValueError(
            "Task group selection is not supported for consolidation"
        )

    # Consolidation always receives complete configurations.
    parallel_by = () if consolidate_only else PARALLEL_BY

    grouped = (
        not consolidate_only
        and (bool(parallel_by) or raw_index is not None)
    )

    if grouped and not list_groups and consolidate_after:
        raise ValueError(
            "Grouped testing requires "
            "CONSOLIDATE_AFTER_INFERENCE=False"
        )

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
            logger.info("Consolidation only: %s", consolidate_only)
            logger.info("Consolidate after testing: %s", consolidate_after)

            job_log = link_job_log(log_dir)
            if job_log is not None:
                logger.info("Job log: %s", job_log)

        if grouped or list_groups:
            groups = experiment_task_groups(
                candidates,
                parallel_by,
            )

            if list_groups:
                report_task_groups(
                    logger,
                    root,
                    groups,
                    parallel_by,
                    machine=MACHINE,
                )
                return

            group = select_task_group(
                groups,
                int(raw_index) if raw_index is not None else None,
            )

            selected = list(group.iter_configurations())

            logger.info(
                "Selected group %d/%d: %s (%d tasks)",
                group.index,
                len(groups),
                group.key,
                len(group.tasks),
            )

        else:
            selected = [(s, None) for s in candidates]

        settings = [
            (match_saved_settings(s), task_keys)
            for s, task_keys in selected
        ]

        logger.print(
            f"Found {len(settings)} matching experiment(s)."
        )

        for s, task_keys in settings:
            if consolidate_only:
                consolidate_setting(
                    s,
                    options=STANDARD_INFERENCE,
                )
            else:
                infer_standard_setting(
                    s,
                    options=STANDARD_INFERENCE,
                    consolidate=consolidate_after,
                    task_keys=task_keys,
                )


if __name__ == "__main__":
    main()
