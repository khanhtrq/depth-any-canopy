import os
import sys
import uuid
from pathlib import Path

import comet_ml
import hydra
import lightning as pl
import torch
from dataset import GediSentinelDataModule
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    TQDMProgressBar,
)
from lightning.pytorch.loggers import CometLogger
from lightning_model import DepthAnythingV2Module
from omegaconf import DictConfig, OmegaConf
from torch.distributed.elastic.multiprocessing.errors import record
from carbon_stock import write_region_statistics
from distributed_runtime import launch_workers, evaluation_checkpoint_paths
from evaluate_rh98 import write_study_area_comparison
from prediction_map import merge_region_predictions, resolve_prediction_layouts
from training_curves import TrainingCurves


def make_data_module(config, regions=None, max_height=None):
    if regions is None:
        regions = config.regions.split("-") if isinstance(config.regions, str) else config.regions
    layouts = config.get("prediction_layouts")
    return GediSentinelDataModule(
        gedi_folder=config.gedi_folder,
        sentinel_folder=config.sentinel_folder,
        regions=regions,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        ratio_train=config.ratio_train,
        all_train_data=config.all_train_data,
        max_height=config.max_height if max_height is None else max_height,
        prediction_layouts=OmegaConf.to_container(layouts, resolve=True) if layouts is not None else {},
        region_subdirs=config.get("region_subdirs", {}),
        input_halo=config.get("input_halo", 0),
    )


def training_regions(configured_regions):
    regions = configured_regions.split("-") if isinstance(configured_regions, str) else configured_regions
    required = {"zone_1", "zone_2", "zone_4"}
    zone_names = [region.removesuffix("_2019_cloud20_halo32") for region in regions]
    zones = [region for region, name in zip(regions, zone_names) if name in required]
    if len(zones) != len(required) or not required.issubset(zone_names):
        raise ValueError("List zones 1, 2, and 4 once each in dataset.regions.")
    return zones


def finish_predictions(data_modules, study_module, experiment_id):
    for data_module in data_modules:
        if not hasattr(data_module, "predict_dataset"):
            data_module.setup("predict")
    for label in ("best", "last"):
        prediction_root = Path("inference_predictions") / experiment_id / label
        statistics = []
        for data_module in data_modules:
            statistics.extend(merge_region_predictions(
                data_module.predict_dataset, data_module.prediction_layouts,
                prediction_root, write_summary=False,
            ))
        write_region_statistics(prediction_root / "region_statistics.csv", statistics)
        if study_module is not None:
            dataset = study_module.predict_dataset
            layouts = resolve_prediction_layouts(dataset, study_module.prediction_layouts)
            output = Path("evaluation_results") / "study_area_comparison" / experiment_id / label
            print(f"Writing study-area comparison to {output.resolve()}", flush=True)
            write_study_area_comparison(output, dataset, layouts, prediction_root)
    print("Prediction completed", flush=True)


@hydra.main(config_path="configs", config_name="default", version_base=None)
@record
def main(args: DictConfig):
    experiment_id = os.environ.get("CANOPY_RUN_ID") or uuid.uuid4().hex
    driver = launch_workers(
        OmegaConf.to_container(args.trainer, resolve=True), torch.cuda.device_count(),
        __file__, sys.argv[1:], run_id=experiment_id,
    )
    pl.seed_everything(42)
    torch.set_float32_matmul_precision("medium")
    
    print("Starting")

    print(args)
    study_config = args.get("study_areas")
    if study_config is not None and args.dataset.all_train_data:
        raise ValueError("Use dataset.all_train_data=false to keep the three-zone test set held out.")
    regions = training_regions(args.dataset.regions) if study_config is not None else None
    data_module = make_data_module(args.dataset, regions)
    study_module = None
    data_modules = [data_module]
    if study_config is not None:
        study_module = make_data_module(study_config, max_height=data_module.max_height)
        if set(data_module.regions) & set(study_module.regions):
            raise ValueError("Training zones and study areas must use distinct region names.")
        data_modules.append(study_module)
    if driver:
        # All GPU processes have exited; large CPU maps cannot block DDP teardown.
        finish_predictions(data_modules, study_module, experiment_id)
        return
    model = DepthAnythingV2Module(**args.model)
    model.defer_map_merge = True

    logger = False
    if args.logger:
        logger = CometLogger(
            project_name="depth-any-canopy",
            workspace="",
            experiment_name="",
            save_dir="comet-logs",
            offline=False,
            auto_output_logging=False,
        )

    checkpoint_callback = ModelCheckpoint(
        monitor="val_Loss(MSE)",
        dirpath=f"checkpoints/{experiment_id}",
        filename="depth-any-canopy-{epoch:02d}-{val_loss:.2f}",
        save_top_k=3,
        save_last=True,
        mode="min",
    )

    early_stopping = EarlyStopping(
        monitor="val_MAE", patience=20, mode="min", verbose=True
    )

    lr_monitor = LearningRateMonitor(logging_interval="step")
    progress_bar = TQDMProgressBar(refresh_rate=10)

    # callback = [checkpoint_callback, early_stopping, progress_bar]
    # No early stopping 
    callback = [checkpoint_callback, progress_bar, TrainingCurves(f"training_curves/{experiment_id}")]
    if logger:
        callback.append(lr_monitor)

    trainer = pl.Trainer(
        **args.trainer,
        logger=logger,
        callbacks=callback,
        log_every_n_steps=50,
        precision="32-true" if args.model.encoder == "vitl" else "32-true",
        limit_val_batches=1.0,
        val_check_interval=1.0,
        enable_progress_bar=True,
        enable_model_summary=False
    )

    checkpoint_path = args.get("checkpoint_path")
    if checkpoint_path:
        print(f"Skipping training; evaluating and predicting from {checkpoint_path}", flush=True)
    else:
        print("Fitting to trainer", flush=True)
        trainer.fit(model, datamodule=data_module)

    best_path, last_path = evaluation_checkpoint_paths(
        trainer, checkpoint_callback, checkpoint_path
    )

    model.test_report_dir = Path("evaluation_results") / "testset" / experiment_id
    print("Testing best model", flush=True)
    model.evaluation_label = "best"
    trainer.test(model, datamodule=data_module, ckpt_path=best_path)
    print("Testing last model", flush=True)
    model.evaluation_label = "last"
    trainer.test(model, datamodule=data_module, ckpt_path=last_path)

    # Directly launched distributed ranks share rank zero's output directory.
    experiment_id = trainer.strategy.broadcast(experiment_id, src=0)
    for label, checkpoint in (("best", best_path), ("last", last_path)):
        model.prediction_root = Path("inference_predictions") / experiment_id / label
        print(f"Predicting with {label} checkpoint to {model.prediction_root.resolve()}", flush=True)
        for prediction_module in data_modules:
            trainer.predict(model, datamodule=prediction_module, ckpt_path=checkpoint,
                            return_predictions=False)
    if trainer.is_global_zero and os.environ.get("CANOPY_DEFER_MAP_MERGE") != "1":
        finish_predictions(data_modules, study_module, experiment_id)

if __name__ == "__main__":
    main()
