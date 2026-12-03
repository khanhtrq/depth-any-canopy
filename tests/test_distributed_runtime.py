import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

from distributed_runtime import launch_workers, worker_count, evaluation_checkpoint_paths


class DistributedRuntimeTests(unittest.TestCase):
    def test_checkpoint_paths_override_stale_worker_state(self):
        callback = SimpleNamespace(best_model_path="deleted-epoch53.ckpt", last_model_path="last.ckpt")
        trainer = SimpleNamespace(is_global_zero=False, strategy=Mock())
        trainer.strategy.broadcast.return_value = ("epoch67.ckpt", "last.ckpt")
        self.assertEqual(evaluation_checkpoint_paths(trainer, callback),
                         ("epoch67.ckpt", "last.ckpt"))
        trainer.strategy.broadcast.assert_called_once_with(None, src=0)
        trainer.strategy.barrier.assert_called_once_with()

    def test_rank_zero_publishes_saved_checkpoint_paths(self):
        callback = SimpleNamespace(best_model_path="best.ckpt", last_model_path="last.ckpt")
        trainer = SimpleNamespace(is_global_zero=True, strategy=Mock())
        trainer.strategy.broadcast.side_effect = lambda paths, src: paths
        self.assertEqual(evaluation_checkpoint_paths(trainer, callback), ("best.ckpt", "last.ckpt"))
        trainer.strategy.broadcast.assert_called_once_with(("best.ckpt", "last.ckpt"), src=0)
        callback.best_model_path = ""
        with self.assertRaises(RuntimeError):
            evaluation_checkpoint_paths(trainer, callback)

    def test_recovery_does_not_require_initialized_strategy(self):
        self.assertEqual(evaluation_checkpoint_paths(None, None, "/saved/last.ckpt"),
                         ("/saved/last.ckpt", "/saved/last.ckpt"))

    def test_device_selection(self):
        for devices, expected in [(1, 1), (2, 2), ("auto", 2), (-1, 2),
                                  ([0, 1], 2), ("0,1", 2)]:
            with self.subTest(devices=devices):
                self.assertEqual(worker_count({"devices": devices}, 2), expected)
        self.assertEqual(worker_count({"devices": "auto"}, 0), 1)
        self.assertEqual(worker_count({"devices": 2, "num_nodes": 2}, 2), 1)
        self.assertEqual(worker_count({"devices": 2, "strategy": "ddp_spawn"}, 2), 1)

    @patch.dict(os.environ, {}, clear=True)
    @patch("distributed_runtime.subprocess.run")
    def test_one_launch_preserves_overrides_and_defers_merge(self, run):
        overrides = ["trainer.devices=2", "+trainer.strategy=ddp_find_unused_parameters_true",
                     "dataset.gedi_folder={zone1:/path with spaces/GEDI}"]
        self.assertTrue(launch_workers({"devices": 2}, 2, "main.py", overrides, run_id="canopy-run"))
        run.assert_called_once()
        command = run.call_args.args[0]
        self.assertEqual(command[:4], [sys.executable, "-u", "-m", "torch.distributed.run"])
        self.assertIn("--nproc_per_node=2", command)
        self.assertEqual(command[-3:], overrides)
        self.assertTrue(run.call_args.kwargs["check"])
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["CANOPY_DEFER_MAP_MERGE"], "1")
        self.assertEqual(env["HYDRA_FULL_ERROR"], "1")
        self.assertEqual(env["CANOPY_RUN_ID"], "canopy-run")

    @patch("distributed_runtime.subprocess.run")
    def test_workers_and_single_device_do_not_launch_recursively(self, run):
        for env in ({"LOCAL_RANK": "0"}, {"LOCAL_RANK": "1"}, {"RANK": "0"}):
            with patch.dict(os.environ, env, clear=True):
                self.assertFalse(launch_workers({"devices": 2}, 2, "main.py", []))
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(launch_workers({"devices": 1}, 2, "main.py", []))
        run.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    @patch("distributed_runtime.subprocess.run", side_effect=subprocess.CalledProcessError(1, "torchrun"))
    def test_worker_failure_is_not_reported_as_success(self, run):
        with self.assertRaises(subprocess.CalledProcessError):
            launch_workers({"devices": 2}, 2, "main.py", [])


if __name__ == "__main__":
    unittest.main()
