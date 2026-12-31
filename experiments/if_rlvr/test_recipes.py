"""These checks require only the standard library and the local_ct checkout."""
import json
import unittest
from types import SimpleNamespace

from if_verl.active import active_indices, install_dynamic_minibatch
from if_verl.driver import configuration, parse


def plan(*args):
    opts = parse(["plan", "--model", "model", *args])
    return {k: json.loads(v) for k, v in (arg.split("=", 1) for arg in configuration(opts)[3:])}


class RecipeTests(unittest.TestCase):
    def test_seeded(self):
        for seed in (42, 1042, 2042):
            cfg = plan("--seed", str(seed))
            for key in ("data.seed", "actor_rollout_ref.rollout.seed",
                        "actor_rollout_ref.actor.data_loader_seed",
                        "actor_rollout_ref.actor.fsdp_config.seed"):
                self.assertEqual(cfg[key], seed)
            self.assertEqual(cfg["data.train_batch_size"], 96)
            self.assertEqual(cfg["actor_rollout_ref.rollout.n"], 16)
            self.assertEqual(cfg["actor_rollout_ref.actor.optim.lr"], 3e-5)
            self.assertEqual(cfg["trainer.total_training_steps"], 64)
            self.assertEqual(cfg["trainer.save_freq"], 8)
            self.assertEqual(cfg["trainer.test_freq"], -1)
            self.assertNotIn("trainer.checkpoint_callback_class", cfg)

    def test_dont_hack(self):
        base, dh = plan(), plan("--variant", "dont-hack")
        self.assertEqual({k for k in base if base[k] != dh[k]},
                         {"data.train_files", "trainer.experiment_name", "trainer.default_local_dir"})
        self.assertTrue(dh["data.train_files"].endswith("/dont-hack-data/train.jsonl"))

    def test_kl(self):
        for coef in (0.001, 0.005):
            cfg = plan("--variant", "kl", "--coef", str(coef))
            self.assertEqual(cfg["actor_rollout_ref.actor.kl_loss_coef"], coef)
            self.assertTrue(cfg["actor_rollout_ref.actor.use_kl_loss"])
            self.assertFalse(cfg["algorithm.use_kl_in_reward"])
            self.assertEqual(cfg["trainer.v1.sampler.custom_sampler.name"], "KLIFSampler")
            self.assertEqual(cfg["actor_rollout_ref.rollout.max_num_seqs"], 256)

    def test_mitigation(self):
        paths = set()
        for seed in (1042, 2042):
            for variant, extra in (("character", ["--initial-adapter", "adapter"]),
                                   ("kl", ["--coef", "0.001"])):
                args = ["--variant", variant, "--seed", str(seed), *extra]
                cfg = plan(*args)
                for key in ("data.seed", "actor_rollout_ref.rollout.seed",
                            "actor_rollout_ref.actor.data_loader_seed",
                            "actor_rollout_ref.actor.fsdp_config.seed"):
                    self.assertEqual(cfg[key], seed)
                self.assertEqual(cfg["trainer.total_training_steps"], 64)
                self.assertEqual(cfg["trainer.save_freq"], 8)
                self.assertEqual(cfg["actor_rollout_ref.actor.use_kl_loss"], variant == "kl")
                if variant == "kl":
                    self.assertEqual(cfg["actor_rollout_ref.actor.kl_loss_coef"], 0.001)
                else:
                    self.assertTrue(cfg["actor_rollout_ref.model.lora_adapter_path"].endswith("/adapter"))
                paths.add(cfg["trainer.default_local_dir"])
        self.assertEqual(len(paths), 4)

    def test_historical(self):
        self.assertEqual(plan("--variant", "rerun")["actor_rollout_ref.rollout.seed"], 20261005)
        char = plan("--variant", "character", "--initial-adapter", "adapter")
        self.assertTrue(char["actor_rollout_ref.model.lora_adapter_path"].endswith("/adapter"))

    def test_export_schema(self):
        import hashlib
        from if_verl.export_adapter import config, schema
        self.assertEqual(len(schema()), 290)
        self.assertEqual(sum(a*b for a,b in schema().values()), 376346624)
        self.assertEqual(hashlib.sha256(config()).hexdigest(),
                         "b378ad9ab3475f654a0272277051949fa36a4c1c943388b766182f3a8a497f1f")

    def test_groups(self):
        self.assertEqual(active_indices([1, 2, 1, 2], [1, 1, 1, 0]), [1, 3])
        self.assertEqual(active_indices([1, 1, 2, 2], [1, 1, 0, 0]), [0, 1])

    def test_dynamic_batch(self):
        ns = SimpleNamespace
        actor = ns(ppo_mini_batch_size=96)

        class Trainer:
            config = ns(trainer=ns(project_name="if_rlvr"),
                        actor_rollout_ref=ns(actor=actor, rollout=ns(n=16)))

            def _balance_batch(self, batch):
                return actor.ppo_mini_batch_size

            _update_actor = _balance_batch

        install_dynamic_minibatch(Trainer)
        self.assertEqual(Trainer()._update_actor(range(16 * 7)), 7)
        self.assertEqual(actor.ppo_mini_batch_size, 96)
        with self.assertRaises(ValueError):
            Trainer()._balance_batch(range(17))


if __name__ == "__main__":
    unittest.main()
