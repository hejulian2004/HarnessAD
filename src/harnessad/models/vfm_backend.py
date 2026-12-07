from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from harnessad.core.common import resolve
from harnessad.core.file_integrity import IMMUTABLE_FILES, verify_file
from harnessad.core.managed_runtime import managed

IMAGE_SIZE = 768
WEIGHT_FIELDS = {
    'backbone': 'model_state_dict',
    'decoder': 'decoder_state_dict',
    'predictor': 'predictor_state_dict',
}

def verified_paths(asset):
    runtime = asset.get('vfm_backend')
    if asset.get('family') != 'anomalyvfm' or not isinstance(runtime, dict) or set(runtime) != {
        'source_root', 'radio_root', 'radio_weights',
    }:
        raise ValueError('AnomalyVFM assets must specify vfm_backend source_root, radio_root and radio_weights')
    source, radio, weights = (resolve(runtime[key]) for key in ('source_root', 'radio_root', 'radio_weights'))
    checkpoint = resolve(asset['checkpoint'])
    required = (
        checkpoint, weights, source/'decoder.py', source/'radio_local.py',
        source/'models/__init__.py', source/'models/radio.py', source/'peft_local/peft_func.py',
        radio/'hubconf.py',
    )
    if managed():
        for name, directory in (('source_root', source), ('radio_root', radio)):
            if not directory.is_dir():
                raise ValueError(f'AnomalyVFM {name} must be an existing directory: {directory}')
        for path in required:
            if not path.is_file():
                raise ValueError(f'AnomalyVFM source or weight must be an existing file: {path}')
        return source, radio, weights, checkpoint
    files = asset.get('files')
    if not isinstance(files, dict):
        raise ValueError('AnomalyVFM asset.files must map absolute paths to SHA-256 hashes')
    pins = {resolve(path): checksum for path, checksum in files.items()}
    if len(pins) != len(files):
        raise ValueError('AnomalyVFM asset.files contains duplicate paths')
    required = set(required)
    for root in (source/'models', source/'peft_local', radio/'radio'):
        required.update(root.rglob('*.py'))
    for path in sorted(required):
        if path.resolve() != path or path not in pins:
            raise ValueError(f'Missing canonical AnomalyVFM source or weight pin: {path}')
        verify_file(path, pins[path], cache=IMMUTABLE_FILES)
    return source, radio, weights, checkpoint

@contextmanager
def _source_path(path):
    sys.path.insert(0, str(path))
    try:
        yield
    finally:
        sys.path.remove(str(path))

def load_model(asset):
    import torch
    from torch import nn

    source, radio, weights, checkpoint = verified_paths(asset)
    original_load = torch.hub.load

    def radio_hub(repo, entry, **kwargs):
        if (repo, entry, kwargs.get('version')) != ('NVlabs/RADIO', 'radio_model', 'radio_v2.5-l'):
            raise ValueError('Unexpected AnomalyVFM backbone request')
        kwargs.pop('skip_validation', None)
        return original_load(str(radio), entry, source='local', **kwargs)

    def radio_weight(url, **kwargs):
        if not url.split('?', 1)[0].endswith('/radio-v2.5-l_half.pth.tar'):
            raise ValueError('Unexpected RADIO weight request')
        return torch.load(weights, map_location='cpu', weights_only=False)

    with _source_path(source):
        from models.radio import RADIO
        from decoder import SimpleDecoder, SimplePredictor
        from peft_local.peft_func import PeftType

        if not managed():
            for module in (sys.modules['models.radio'], sys.modules['decoder'], sys.modules['peft_local.peft_func']):
                if not Path(module.__file__).resolve().is_relative_to(source):
                    raise ValueError('AnomalyVFM imported a module outside the pinned upstream source')
        with patch('torch.hub.load', radio_hub), patch('torch.hub.load_state_dict_from_url', radio_weight):
            backbone = RADIO(IMAGE_SIZE).float()

    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    backbone.add_peft(64, peft_type=PeftType.DORA)

    class AnomalyVFM(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.decoder = SimpleDecoder(1024, 1, 1)
            self.predictor = SimplePredictor(3072)

        def forward(self, image):
            summary, features = self.backbone(image)
            features = features.permute(0, 2, 1).reshape(-1, 1024, IMAGE_SIZE // 16, IMAGE_SIZE // 16)
            mask, confidence = self.decoder(features)
            return self.predictor(summary).squeeze(1), mask, confidence

    model = AnomalyVFM()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    for module, name in WEIGHT_FIELDS.items():
        getattr(model, module).load_state_dict(state[name], strict=True)
    return model
