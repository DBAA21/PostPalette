"""Vehicle decision boundaries and compatibility with existing scratch checkpoints."""
import unittest
import numpy as np
import torch
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import vehicle_refinement
from models import ModelError
from scratch.vehicle_group import aggregate,fit,evaluate
from scratch.photo_tags import PhotoTagCNN
from scratch.vehicle_refiner import VehicleRefiner, thresholds, metrics


class VehicleRefinementTests(unittest.TestCase):
    def test_feature_exposure_preserves_the_existing_network_output(self):
        model=PhotoTagCNN(width=32,architecture='residual_v3',input_size=128).eval()
        with torch.inference_mode():
            pixels=torch.zeros(1,3,128,128)
            self.assertEqual(tuple(model.encode(pixels).shape),(1,384))
            torch.testing.assert_close(model(pixels),model.head(model.encode(pixels)))

    def test_calibration_does_not_enable_unsupported_vehicle_classes(self):
        predictions=np.full((30,4),.8);truth=np.zeros((30,4))
        truth[:15,0]=1;predictions[15:,0]=.1
        gates,evidence=thresholds(predictions,truth)
        self.assertLessEqual(gates[0],.8)
        self.assertTrue(all(value>1 for value in gates[1:]))
        self.assertTrue(all(value is None for value in evidence[1:]))

    def test_cooccurring_car_and_bus_are_not_counted_as_subtype_confusion(self):
        probabilities=np.array([[.9,.1,.9,.1],[.9,.9,.1,.1]])
        truth=np.array([[1,0,1,0],[1,0,0,0]])
        report=metrics(probabilities,truth,[.8]*4)
        self.assertEqual(report['single_type_images'],1)
        self.assertEqual(report['wrong_subtype_images'],1)
        self.assertEqual(report['correct'],3)

    def test_constant_frozen_features_do_not_produce_nonfinite_outputs(self):
        model=VehicleRefiner(features=8)
        model.scale.zero_()
        self.assertTrue(torch.isfinite(model(torch.ones(3,8))).all())

    def test_optional_cnn_uses_images_and_independent_vehicle_logits(self):
        model=VehicleRefiner(strategy='cnn').eval()
        with torch.inference_mode():
            output=model(torch.zeros(2,3,128,128))
        self.assertEqual(tuple(output.shape),(2,4))
        self.assertTrue(torch.isfinite(output).all())

    def test_missing_optional_release_preserves_original_outputs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(vehicle_refinement,'ARTIFACTS',Path(folder)):
            original=torch.ones(80)
            result,gates,labels=vehicle_refinement.refine_objects(torch.zeros(1,384),original,[1.1]*80)
            self.assertIs(result,original)
            self.assertEqual(gates,[1.1]*80)
            self.assertEqual(labels,[])

    def test_refiner_rejects_a_different_base_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(vehicle_refinement,'ARTIFACTS',Path(folder)):
            root=Path(folder);(root/'vehicle_refiner').mkdir();(root/'photo_tags').mkdir()
            (root/'photo_tags/best.pt').write_bytes(b'different scratch checkpoint')
            (root/'vehicle_refiner/activated.json').write_text(json.dumps({'base_sha256':'wrong','epoch':1,'enabled_labels':['car']}))
            torch.save({'task':'vehicle_refiner','initialization':'random','base_sha256':'wrong','labels':list(('car','truck','bus','train'))},root/'vehicle_refiner/best.pt')
            vehicle_refinement._load.cache_clear()
            with self.assertRaises(ModelError):
                vehicle_refinement.refine_objects(torch.zeros(1,384),torch.ones(80),[1.1]*80)
            vehicle_refinement._load.cache_clear()

    def test_broad_group_never_replaces_a_supported_exact_subtype(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(vehicle_refinement,'ARTIFACTS',Path(folder)):
            directory=Path(folder)/'vehicle_group';directory.mkdir()
            (directory/'policy.json').write_text('{}')
            # It must return before loading/using any coarse policy.
            self.assertIsNone(vehicle_refinement.broad_vehicle([{'id':'car','score':.9,'suggested':True}]))
            self.assertIsNone(vehicle_refinement.broad_vehicle([{'id':'car','score':.5,'suggested':False,'refined':True}]))

    def test_group_calibration_uses_supported_examples_and_retains_uncertainty(self):
        p=np.full((60,4),.05);truth=np.zeros((60,4));p[:30,:2]=.8;truth[:30,0]=1
        policy=fit(p,truth,[1.1]*4)
        self.assertIsNotNone(policy)
        result=evaluate(policy,p,truth,[1.1]*4)
        self.assertEqual(result['correct'],30)
        self.assertEqual(result['precision'],1)
        self.assertIsNone(fit(p,np.zeros_like(truth),[1.1]*4))

    def test_confirmed_broad_group_preserves_the_unconfirmed_subtype_in_writing(self):
        from photo_posts import write_photo_post
        with patch('photo_posts.rewrite_post',return_value={'versions':['a','b','c']}) as writer:
            write_photo_post(['vehicle'],'','concise',True)
            self.assertIn('exact type uncertain',writer.call_args.args[0])


if __name__=='__main__':unittest.main()
