"""Training state is opt-in and never inferred from unrelated files."""

import contextlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from d4gig.air_training import backbone as air, head as air_head, sampling
from d4gig.urban_training import backbone as urban, head as urban_head
from d4gig.support16 import training_state as guard


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runs = (
            (air, '--virtual-clean', 'Weight/PCNet-last.pth'),
            (urban, '--virtual-clean', 'Weight/PCNet-last.pth'),
            (air_head, '--backbone', 'state.pth'),
            (urban_head, '--checkpoint', 'head_resume.pth'),
        )

    def command(self, module, option):
        return ['--data-root', str(self.root), '--output', str(self.root / module.__name__),
                option, str(self.root / 'input'), '--device', 'cpu']

    def test_default_never_reads_state_or_overwrites(self):
        for module, option, name in self.runs:
            with self.subTest(module=module.__name__), patch('torch.load') as load:
                path = self.root / module.__name__ / name
                path.parent.mkdir(parents=True)
                path.write_bytes(b'untouched')
                with self.assertRaisesRegex(FileExistsError, '--resume'):
                    module.main(self.command(module, option))
                load.assert_not_called()
                self.assertEqual(path.read_bytes(), b'untouched')

    def test_missing_and_inference_only_checkpoints(self):
        for module, option, name in self.runs:
            with self.subTest(module=module.__name__):
                args = self.command(module, option) + ['--resume']
                with self.assertRaisesRegex(FileNotFoundError, '--resume'):
                    module.main(args)
                path = self.root / module.__name__ / name
                self.assertFalse(path.parent.exists())
                path.parent.mkdir(parents=True)
                torch.save({'model_state_dict': {'weight': torch.ones(1)}}, path)
                with self.assertRaisesRegex(ValueError, '--resume'):
                    module.main(args)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_abbreviations_do_not_opt_in(self):
        for module, option, _ in self.runs:
            with self.subTest(module=module.__name__), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit), patch('torch.load', side_effect=AssertionError):
                    module.main(self.command(module, option) + ['--res'])

    def test_guard_checks_only_training_outputs(self):
        (self.root / 'Weight').mkdir()
        for name in ('unrelated.pth', 'Weight/other.pth', 'notes.json', 'air_split.json'):
            (self.root / name).touch()
        for kind, name in (('backbone', 'Weight/PCNet-best-through-E030.pth'),
                           ('backbone', 'history.jsonl'), ('backbone', 'sampling.json'),
                           ('urban_head', 'head_best_through_step01000.pth'),
                           ('urban_head', 'train_losses.csv'), ('air_head', 'head_step_00100.pth'),
                           ('air_head', 'samples.json'), ('air_head', 'head_best.pth')):
            with self.subTest(kind=kind, filename=name):
                self.assertIsNone(guard.training_state(self.root, kind, False))
                item = self.root / name
                item.touch()
                with self.assertRaises(FileExistsError):
                    guard.training_state(self.root, kind, False)
                item.unlink()

    def test_matching_head_state_uses_restricted_loader(self):
        weights = {'weight': torch.ones(1)}
        best = dict(step=1, head_state_dict=weights, config={'steps': 2})
        common = dict(step=1, best=best, history=[{'step': 1}],
                      optimizer={'state': {0: {'step': 1}}, 'param_groups': [{'params': [0]}]})
        for kind, name, extra in (
                ('air_head', 'state.pth', dict(head=weights, config=best['config'])),
                ('urban_head', 'head_resume.pth', dict(identity={}, manifest_hash='sample', last=best,
                                                       losses_log=[{'step': 1}], milestones={}))):
            torch.save(dict(common, **extra), self.root / name)
            with self.subTest(kind=kind), patch.object(guard, 'load_checkpoint_file',
                                                     side_effect=AssertionError):
                self.assertEqual(guard.training_state(self.root, kind, True)['step'], 1)

    def test_air_manifest_check_writes_nothing(self):
        output = self.root / 'new'
        source = {'rows': [{'tile': 'Beijing', 'id': 'one'}]}
        sample = np.ones((1, 1))
        with patch.object(sampling, 'make_manifest', return_value=source), \
                patch.object(sampling, 'read_channel', return_value=(sample, sample > 0)), \
                patch.object(sampling, 'build_adaptation_manifest', return_value={'example': True}):
            raw = sampling.resolve_split(self.root, output, read_only=True)
            self.assertFalse(output.exists())
            saved = sampling.resolve_split(self.root, output)
            self.assertEqual(raw, saved.read_bytes())

    def test_backbone_requires_matching_experiment_and_rng(self):
        weights = {'weight': torch.ones(1)}
        config = {'experiment': 'test', 'model_config': {}}
        record = dict(epoch=1, best_epoch=1)
        best = dict(config, completed_epoch=1, model_state_dict=weights)
        generators = {k: torch.Generator() for k in ('train', 'loader_validation', 'split')}
        state = dict(best, format=air.FORMAT, phase='g', best=1., best_epoch=1,
                     best_prediction_payload=best, last_epoch_record=record, run_config=config,
                     ema_state_dict=weights, rng_state=air.capture_rng_state(generators),
                     optimizer_state_dict={'state': {0: {'step': 1}}, 'param_groups': [{'params': [0]}]})
        path = self.root / 'Weight' / 'PCNet-last.pth'
        path.parent.mkdir()
        torch.save(state, path)
        read = guard.training_state(self.root, 'backbone', True, experiment='test')
        self.assertEqual(read['completed_epoch'], 1)
        with self.assertRaisesRegex(ValueError, 'another experiment'):
            guard.training_state(self.root, 'backbone', True, experiment='other')
        del state['rng_state']['generators']['split']
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, 'random generator'):
            guard.training_state(self.root, 'backbone', True, experiment='test')

    def test_check_config_skips_state(self):
        output = self.root / urban.__name__
        (output / 'Weight').mkdir(parents=True)
        path = output / 'Weight' / 'PCNet-last.pth'
        path.write_bytes(b'untouched')
        with patch('d4gig.urban_training.augmentation.VirtualPool') as pool, \
                patch('torch.load', side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
            pool.return_value.policy.return_value = {}
            urban.main(self.command(urban, '--virtual-clean') + ['--resume', '--check-config'])
        self.assertEqual(list(output.iterdir()), [output / 'Weight'])
        self.assertEqual(path.read_bytes(), b'untouched')

    def test_urban_head_round_trip_and_mismatch(self):
        # Exercise CLI identity, prediction-only backbone loading, AdamW and disk
        # state using tiny synthetic batches in place of the dataset and losses.
        checkpoint = Path(__file__).resolve().parents[1] / 'weights/urbansar/backbone.pth'
        output = self.root / 'urban'
        args = ['--output', str(output), '--data-root', str(self.root), '--device', 'cpu',
                '--checkpoint', str(checkpoint), '--steps', '1', '--validation-tiles', '2']
        batch = np.ones((2, 1, 4, 4), dtype=np.float32)

        def objective(model, inputs):
            loss = sum(p.square().mean() for p in model.parameters())
            return dict.fromkeys(urban_head.LOSS_KEYS, loss), 1, {}

        with contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(urban_head, 'make_batches', return_value=(batch, batch, {})))
            stack.enter_context(patch.object(urban_head, 'build_inputs', return_value=({10: None}, None)))
            stack.enter_context(patch.object(urban_head, 'validate', return_value=(1., {})))
            loss = stack.enter_context(patch.object(urban_head, 'objective', side_effect=objective))
            urban_head.main(args)
            self.assertNotIn('resume', json.loads((output / 'config.json').read_text('utf-8')))
            best = output / 'head_best.pth'
            best.unlink()
            urban_head.main(args + ['--resume'])
            self.assertEqual(guard.load_weights(best)['step'], 1)
            self.assertEqual(loss.call_count, 1)
            original = best.read_bytes()
            with self.assertRaisesRegex(ValueError, 'does not match'):
                urban_head.main(args + ['--resume', '--seed', '87'])
            self.assertEqual(original, best.read_bytes())


if __name__ == '__main__':
    unittest.main()
