import hashlib
import json
import os

from pathlib import Path
from typing import Literal
from collections.abc import Sequence

from earthml import ParallelDimension

from earthml.experiments import (
    ExecutionSettings,
    InferenceSettings,
    ExperimentTaskGroup,
    ExperimentCompletion,
    TaskSelection,
    inspect_completion,
)

from machines.profile import (
    MachineProfile,
    match_saved_settings,
)

# ==========================================================
# Workflow definitions
# ==========================================================

WorkflowStage = Literal[
    "train",
    "test",
    "consolidate",
]

WorkflowMode = Literal[
    "train",
    "test",
    "train_test",
    "test_only",
    "consolidate",
]

WORKFLOW_STAGES: dict[
    WorkflowMode,
    tuple[WorkflowStage, ...],
] = {
    "train": ("train",),
    "test": ("test", "consolidate"),
    "train_test": ("train", "test", "consolidate"),
    "test_only": ("test",),
    "consolidate": ("consolidate",),
}


def resolve_workflow(
    workflow: str,
) -> tuple[WorkflowStage, ...]:

    if workflow not in WORKFLOW_STAGES:
        raise ValueError(f"Unknown workflow: {workflow!r}")

    return WORKFLOW_STAGES[workflow]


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

# ==========================================================
# Completion-aware planning
# ==========================================================

def resolve_pending_tasks(
    state: ExperimentCompletion,
    *,
    stages: tuple[WorkflowStage, ...],
    execution: ExecutionSettings,
    options: InferenceSettings,
) -> tuple[TaskSelection, TaskSelection, bool]:
    """
    Resolve artifact completion state into workflow requirements.

    Returns:
        Pending training tasks.
        Pending inference tasks.
        Whether consolidation is required.
    """

    train_pending: TaskSelection = frozenset()
    test_pending: TaskSelection = frozenset()

    # ------------------------------------------------------
    # Training
    # ------------------------------------------------------

    if "train" in stages:
        train_pending = (
            state.tasks
            if execution.force_retrain
            else state.training_pending
        )

    # ------------------------------------------------------
    # Inference
    # ------------------------------------------------------

    if "test" in stages:

        test_pending = (
            state.tasks
            if options.force_inference
            else state.inference_pending | train_pending
        )

        # Training invalidates the consolidated manifest.
        # If predictions were previously consolidated, some
        # intermediate stores may have already been removed.
        # Schedule all inference tasks in this configuration.
        if state.consolidated and train_pending:
            test_pending = state.tasks

        # Incomplete training is acceptable only if this
        # workflow will execute the corresponding training.
        blocked = state.inference_blocked - train_pending

        if blocked:
            raise RuntimeError(
                "Inference requires missing training artifacts: "
                f"{sorted(blocked, key=repr)}"
            )

    # ------------------------------------------------------
    # Consolidation
    # ------------------------------------------------------

    consolidate_pending = False

    if "consolidate" in stages:

        if "test" not in stages and state.inference_pending:
            raise RuntimeError(
                "Consolidation requires incomplete inference tasks: "
                f"{sorted(state.inference_pending, key=repr)}"
            )

        consolidate_pending = (
            state.consolidation_pending
            or bool(test_pending)
        )

    return (
        train_pending,
        test_pending,
        consolidate_pending,
    )


def pending_task_groups(
    groups: Sequence[ExperimentTaskGroup],
    *,
    stage: WorkflowStage,
    workflow: str,
    execution: ExecutionSettings,
    options: InferenceSettings,
) -> tuple[int, ...]:
    """
    Return the original indices of groups requiring execution.

    Scientific group membership and ordering remain unchanged.
    Each configuration is inspected only once per planning call.
    """

    stages = resolve_workflow(workflow)

    if stage not in stages:
        raise ValueError(
            f"Stage {stage!r} is not part of workflow {workflow!r}"
        )

    if "train" in stages and execution.dry_run:
        raise ValueError(
            "Disable TRAIN_SETTINGS.dry_run before submission"
        )

    requirements: dict[
        Path,
        tuple[TaskSelection, TaskSelection, bool],
    ] = {}

    pending = []

    for group in groups:
        group_pending = False

        for s, task_keys in group.iter_configurations():

            path = s.exp_dir.resolve()

            if path not in requirements:

                # Apply the same saved-settings validation
                # used by the actual execution entry points.
                if s.config_path.is_file():
                    s = match_saved_settings(s)

                state = inspect_completion(
                    s,
                    options=options,
                )

                try:
                    requirements[path] = resolve_pending_tasks(
                        state,
                        stages=stages,
                        execution=execution,
                        options=options,
                    )
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"{path}: {exc}"
                    ) from exc

            (
                train_pending,
                test_pending,
                consolidate_pending,
            ) = requirements[path]

            if stage == "train":
                required = bool(task_keys & train_pending)

            elif stage == "test":
                required = bool(task_keys & test_pending)

            else:
                required = consolidate_pending

            if required:
                group_pending = True

        if group_pending:
            pending.append(group.index)

    return tuple(pending)


def report_task_groups(
    logger,
    root: Path,
    groups: Sequence[ExperimentTaskGroup],
    parallel_by: tuple[ParallelDimension, ...],
    *,
    machine: MachineProfile,
    stage: WorkflowStage,
    execution: ExecutionSettings,
    options: InferenceSettings,
) -> None:
    """Report the resolved task plan for local and LSF planning."""

    submission_plan = (
        os.environ.get("MLBC_SUBMIT_PLAN") == "1"
    )

    pending = None

    if submission_plan:
        workflow = os.environ.get(
            "MLBC_WORKFLOW",
            "train_test",
        )

        pending = set(
            pending_task_groups(
                groups,
                stage=stage,
                workflow=workflow,
                execution=execution,
                options=options,
            )
        )

    logger.info("Machine profile: %s", machine.name)
    logger.info("Campaign: %s", root.name)
    logger.info("Parallel dimensions: %s", parallel_by)

    if submission_plan:
        logger.info("Workflow: %s", workflow)
        logger.info("Stage: %s", stage)

    for group in groups:

        status = (
            ""
            if pending is None
            else " [PENDING]"
            if group.index in pending
            else " [REUSED]"
        )

        logger.info(
            "Group %d: %s (%d tasks)%s",
            group.index,
            group.key,
            len(group.tasks),
            status,
        )

        for task in group.tasks:
            logger.debug(
                "  %s / %s / member=%s",
                task.settings.output_name,
                task.spec.name,
                task.member,
            )

    logger.info("Total groups: %d", len(groups))

    if submission_plan:

        logger.info(
            "Reused groups: %d",
            len(groups) - len(pending),
        )

        logger.info(
            "Pending groups: %d",
            len(pending),
        )

        assignments, tasks = task_plan_signatures(groups)

        pending_indices = (
            ",".join(str(i) for i in sorted(pending))
            if pending
            else "none"
        )

        print(
            f"MLBC_PLAN\t{machine.name}\t{root.name}\t{len(groups)}",
            flush=True,
        )

        print(
            f"MLBC_SIGNATURE\t{assignments}\t{tasks}",
            flush=True,
        )

        print(
            f"MLBC_PENDING\t{pending_indices}",
            flush=True,
        )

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
