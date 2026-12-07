import numpy as np
from PIL import Image

class LocalDINOv2:
    def __init__(self, weights, device='cuda:0'):
        import torch
        from dinov2.models.vision_transformer import vit_small
        from torchvision import transforms

        self.device = device
        model = vit_small(patch_size=14, img_size=518, block_chunks=0,
                          init_values=1.0, interpolate_antialias=False, interpolate_offset=0.1)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        self.model = model.eval().requires_grad_(False).to(device)
        self.transform = transforms.Compose([
            transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def prepare_image(self, image):
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        tensor = self.transform(image)
        height, width = tensor.shape[-2:]
        grid = (height // 14, width // 14)
        return tensor[:, :grid[0] * 14, :grid[1] * 14], grid

    def extract_features(self, image_tensor):
        import torch

        height, width = image_tensor.shape[-2:]
        count = height // 14 * (width // 14)
        with torch.inference_mode():
            features = self.model.get_intermediate_layers(image_tensor.unsqueeze(0).to(self.device))[0][0]
        if len(features) == count + 1:
            features = features[1:]
        if len(features) != count:
            raise ValueError('DINOv2 returned a feature grid different from the registered image transform')
        return features.cpu().numpy()

def dists2map(distances, image_shape):
    import cv2
    from scipy.ndimage import gaussian_filter

    native = cv2.resize(distances, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_LINEAR)
    return gaussian_filter(native, sigma=4)
