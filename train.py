import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from earthml import (
    ExecutionSettings,
    LOG_EXTERNAL_LOGGERS,
    train,
)
from earthml.logging import (
    get_execution_id,
    logging_scope,
    configure_logging,
    link_job_log,
)

from configs.seasonal import CONFIG
# from configs.weather import CONFIG


EXECUTION = ExecutionSettings(
    torch_workers=0, # seasonal
    # torch_workers=4, # weather
    force_retrain=False,
    dry_run=False,
    deterministic=False,
    cudnn_benchmark=True,
    channels_last=False,
    profiling_mode="full",
    log_every_n_steps=1,
    debug_month_sampler=False,
)


def main() -> None:
    logger = configure_logging()

    if EXECUTION.dry_run:
        for s in CONFIG.iter_settings():
            train(s, execution=EXECUTION)
        return

    application_log_dir = CONFIG.root / "logs"

    with logging_scope(
        logger,
        application_log_dir,
        name="application",
        cumulative=False,
        capture_streams=True,
        external_loggers=LOG_EXTERNAL_LOGGERS,
    ):
        logger.info("Execution: %s", get_execution_id())

        job_log = link_job_log(application_log_dir)

        if job_log is not None:
            logger.info("Job log: %s", job_log)

        for s in CONFIG.iter_settings():
            train(
                s,
                execution=EXECUTION,
            )


if __name__ == "__main__":
    main()
