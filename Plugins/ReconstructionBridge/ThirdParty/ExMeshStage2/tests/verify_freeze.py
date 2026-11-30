"""Focused freeze checks; optional two-update CUDA smoke, never a production run."""

import argparse
import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FreezeChecks(unittest.TestCase):
    def test_syntax_and_imports(self):
        for path in ROOT.rglob("*.py"):
            if ".venv" not in str(path):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for name in ("production", "input_contract", "run", "data.prepare_step5",
                     "reproduction.run", "reproduction.objective", "reproduction.renderer",
                     "reproduction.transport", "evaluation.outputs"):
            importlib.import_module(name)

    def test_preset(self):
        from production import production_config
        c = production_config()
        expected = dict(mode="direct", iterations=1000, direct_samples=32, eval_samples=512,
                        patch_size=24, texture_size=2048, environment_size=[256,512],
                        material_lr=.00125, environment_lr=.0075, chroma_horizon=10000,
                        initial_roughness=.5, initial_environment=.5, metallic=0, seed=20261110,
                        normal_optimization=False, visibility=False, indirect_lighting=False,
                        height=768, width=1024, log_every=1, eval_split="held_out",
                        checkpoint_updates=[500,1000], regularizer="all")
        for key, value in expected.items():
            self.assertEqual(c[key], value, key)
        self.assertEqual(c["regularization_weights"], dict(material_tv=.1,environment_tv=.2,initial_chroma=.1))
        c["environment_size"][0] = 7
        self.assertEqual(production_config()["environment_size"], [256,512])

    def test_cli_and_failure_contract(self):
        from run import main
        help_result = subprocess.run([sys.executable,"-B",str(ROOT/"run.py"),"--help"],
                                     capture_output=True,text=True)
        self.assertEqual(help_result.returncode, 0)
        self.assertIn("--input", help_result.stdout)
        bad = subprocess.run([sys.executable,"-B",str(ROOT/"run.py"),"--iterations","2"],
                             capture_output=True,text=True)
        self.assertEqual(bad.returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/"failed"
            self.assertEqual(main(["--input",str(root/"missing"),"--output",str(output)]), 1)
            result = json.loads((output/"result.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertIn("Missing input file", result["error"]["message"])
            self.assertEqual(result["outputs"], {})
            self.assertEqual(json.loads((output/"configuration.json").read_text())["chroma_horizon"], 10000)
            before = (output/"result.json").read_bytes()
            self.assertEqual(main(["--input",str(root/"missing"),"--output",str(output)]), 2)
            self.assertEqual((output/"result.json").read_bytes(), before)

    def test_success_process_contract(self):
        import run
        from production import production_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def completed_backend(input_dir, folder, config):
                self.assertEqual(config["iterations"], 1000)
                self.assertEqual(config["regularization_weights"]["environment_tv"], .2)
                path = folder/"albedo.png"
                path.write_bytes(b"stub: export itself is checked by the CUDA smoke")
                return {"albedo":str(path)}
            with patch.object(run,"execute",side_effect=completed_backend):
                self.assertEqual(run.main(["--input",str(root/"input"),"--output",str(root/"out")]),0)
            result = json.loads((root/"out/result.json").read_text())
            self.assertEqual(result["status"],"success")
            self.assertEqual(result["completed_iterations"],1000)
            self.assertTrue(Path(result["outputs"]["albedo"]).is_file())
            progress = json.loads((root/"out/progress.json").read_text())
            self.assertEqual((progress["status"],progress["stage"]),("success","complete"))
            self.assertEqual(production_config()["iterations"],1000)

    def test_t1_loss_and_gradient(self):
        import torch
        from reproduction import run
        from reproduction.objective import losses, chroma_weight
        from rendering.rasterizer import DiffuseSurface
        from training.optimization import initialize_pbr_maps, tv
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for actual nvdiffrast texture/gradient test")
        self.assertIs(run.losses, losses)
        torch.manual_seed(20261110)
        device = "cuda"
        rgb = torch.full((4,4,3), .7, device=device)
        maps = initialize_pbr_maps(rgb, texture_size=8, environment_size=(4,8))
        self.assertTrue(torch.all(maps["roughness"] == .5))
        self.assertTrue(torch.all(maps["environment"] == .5))
        with torch.no_grad():
            maps["environment"].copy_(torch.rand_like(maps["environment"])+.1)
        mask = torch.ones((4,4), dtype=torch.bool,device=device)
        uv = torch.rand((4,4,2),device=device)
        surface = DiffuseSurface(uv,mask,None,None,True,None,None)
        prediction = torch.rand((4,4,3),device=device,requires_grad=True)
        reference = torch.rand_like(prediction)
        for step in (0, 999):
            total, terms = losses(prediction,reference,mask,surface,maps,step,10000,"all")
            # Independently reconstruct the historical harness (base + coefficient deltas).
            base = (terms["log_l1"] + .2*terms["d_ssim"] + .1*terms["material_tv"]
                    + .1*terms["environment_tv"] + chroma_weight(step,10000)*terms["chroma"])
            harness = base + (.1-.1)*terms["material_tv"] + (.2-.1)*terms["environment_tv"]
            harness = harness + (.1/.1-1)*chroma_weight(step,10000)*terms["chroma"]
            torch.testing.assert_close(total,harness,rtol=1e-6,atol=1e-7)
            actual_grad = torch.autograd.grad(total,maps["environment"],retain_graph=True)[0]
            base_grad = torch.autograd.grad(base,maps["environment"],retain_graph=True)[0]
            correction = torch.autograd.grad(.1*tv(maps["environment"]),maps["environment"],retain_graph=True)[0]
            self.assertGreater(float(correction.abs().sum()),0)
            torch.testing.assert_close(actual_grad-base_grad,correction,rtol=2e-5,atol=1e-7)
        self.assertAlmostEqual(chroma_weight(999,10000), .1*(1-999/9999))
        self.assertGreater(chroma_weight(999,10000), .09)


def smoke(input_dir):
    import numpy as np
    import torch
    from PIL import Image
    from production import production_config
    from run import execute, write_json
    from input_contract import validate_input
    print("INPUT CONTRACT", json.dumps(validate_input(input_dir)), flush=True)
    config = production_config()
    # Explicitly isolated validation budget; the production preset is never edited.
    config.update(iterations=2, height=96, width=128, texture_size=32, environment_size=[8,16],
                  eval_samples=16, checkpoint_updates=[], resolution=[96,128])
    with tempfile.TemporaryDirectory(prefix="stage2-freeze-smoke-") as tmp:
        folder = Path(tmp)
        write_json(folder/"configuration.json",config)
        outputs = execute(Path(input_dir).resolve(),folder,config)
        assert all(Path(path).is_file() for path in outputs.values())
        with Image.open(outputs["albedo"]) as image:
            assert image.size == (32,32)
        with Image.open(outputs["roughness"]) as image:
            assert image.size == (32,32)
        environment = np.load(outputs["environment"],allow_pickle=False)
        assert environment.shape == (8,16,3) and environment.dtype == np.float32
        tensor = torch.load(folder/"environment_linear.pt",weights_only=True)
        np.testing.assert_array_equal(environment,tensor.numpy())
        assert np.isfinite(environment).all() and (environment >= 0).all()
        checkpoint = torch.load(folder/"checkpoint.pt",map_location="cpu",weights_only=True)
        assert checkpoint["iterations"] == 2
        assert [g["lr"] for g in checkpoint["optimizer"]["param_groups"]] == [.00125,.0075]
        assert "normal" not in checkpoint
        assert all(torch.isfinite(checkpoint[k]).all() for k in ("albedo","roughness","environment"))
        metrics = json.loads((folder/"metrics.json").read_text())
        assert len(metrics["views"]) == 4
        assert len(json.loads((folder/"configuration.json").read_text())["train"]) == 45
        print("CUDA SMOKE PASSED: 49 prepared views, 2 updates, four held-out evaluations, map export", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-input", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(FreezeChecks))
    if not result.wasSuccessful():
        sys.exit(1)
    if args.smoke_input:
        smoke(args.smoke_input)
