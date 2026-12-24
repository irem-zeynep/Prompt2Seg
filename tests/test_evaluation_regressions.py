"""Exercise worker and drawing regressions without loading model packages."""
import ast
from pathlib import Path
from types import SimpleNamespace
import symtable
import unittest
from unittest.mock import Mock

SOURCE = (Path(__file__).resolve().parents[1] / 'prompting.py').read_text()
TREE = ast.parse(SOURCE)


def load_function(name, namespace):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'evaluator-test', 'exec'), namespace)
    return namespace[name]


class EvaluationRegressionTests(unittest.TestCase):
    def test_scheduler_uses_one_unet_prediction_per_step(self):
        source = (Path(__file__).resolve().parents[1] / "prompt2seg_pipeline.py").read_text()
        loop = next(n for n in ast.walk(ast.parse(source))
                    if isinstance(n, ast.For) and isinstance(n.iter, ast.Attribute)
                    and n.iter.attr == "timesteps")
        code = compile(ast.Module(body=[loop], type_ignores=[]), "pipeline-test", "exec")
        for signal in (None, 1, 2):
            with self.subTest(signal=signal):
                unet = Mock(side_effect=lambda *a, **kw: (kw.get("mid_block_additional_residual", 0),))
                scheduler = SimpleNamespace(timesteps=[1], step=Mock())
                controlnet = Mock(return_value=(["down"], signal)) if signal else None
                pipe = SimpleNamespace(unet=unet, scheduler=scheduler, controlnet=controlnet)
                latent = SimpleNamespace(device="cpu", dtype="float32")
                image = Mock(shape=(1, 3, 32, 32))
                exec(code, dict(self=pipe, batch_image_latent=latent, text=None,
                                image=image, cond=image if signal else None))
                unet.assert_called_once()
                scheduler.step.assert_called_once_with(signal or 0, 1, latent)
                if signal:
                    self.assertEqual(unet.call_args.kwargs["down_block_additional_residuals"], ["down"])

    def test_worker_initializes_threshold_in_a_fresh_namespace(self):
        for threshold in (0, 150, 275.5):
            with self.subTest(threshold=threshold):
                loader = Mock(return_value='pipeline')
                namespace = {
                    'mag_thres': 0,
                    'load_coco_api': Mock(return_value='annotations'),
                    'load_gen2seg_pipe_for_mode': loader,
                    'mp': SimpleNamespace(current_process=lambda: SimpleNamespace(_identity=())),
                    'torch': SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0), device=lambda d: d),
                }
                worker = load_function('worker_init', namespace)
                args = SimpleNamespace(dataset='COCO', mag_thres=threshold, annotations_member=None)
                worker('ann.json', .01, 3, 1e-6, 'cpu', 4, [1, 2], args)
                self.assertEqual(namespace['mag_thres'], threshold)
                self.assertEqual(namespace['pipe'], 'pipeline')
                loader.assert_called_once_with(args, 'cpu')

    def test_visualizers_use_the_shared_marker(self):
        symbols = symtable.symtable(SOURCE, 'prompting.py', 'exec')
        for name in ('visualize_annotation', 'visualize_annotation_controlnet'):
            with self.subTest(function=name):
                scope = next(c for c in symbols.get_children() if c.get_name() == name)
                marker = scope.lookup('draw_prompt_star')
                self.assertTrue(marker.is_global())
                self.assertFalse(marker.is_local())
        cv = SimpleNamespace(drawMarker=Mock(), MARKER_STAR=1, LINE_AA=2)
        draw = load_function('draw_prompt_star', {'cv2': cv})
        image = object()
        self.assertIs(draw(image, (3.4, 5.2), marker_size=18, is_positive=True), image)
        self.assertEqual(cv.drawMarker.call_count, 2)
        self.assertEqual(cv.drawMarker.call_args.args[1], (3, 5))
        self.assertEqual(cv.drawMarker.call_args.kwargs['markerSize'], 18)


if __name__ == '__main__':
    unittest.main()
