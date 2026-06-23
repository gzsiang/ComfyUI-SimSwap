import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import onnxruntime as ort
import folder_paths

script_directory = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(folder_paths.models_dir, "simswap")

# ---------------------------------------------------------------------------
#  Global model cache (loaded once, reused across invocations)
# ---------------------------------------------------------------------------
_MODEL_CACHE = {
    "256": None,
    "512": None,
    "arcface_sess": None,
    "app": None,
    "parsing_model": None,
}

HF_ONNX_REPO = "netrunner-exe/Insight-Swap-models-onnx"
HF_PARSING_REPO = "AI2lab/face-parsing.PyTorch"
HF_PARSING_FILE = "79999_iter.pth"
HF_MIRROR = "https://hf-mirror.com"


# ===========================================================================
#  MODEL DOWNLOAD HELPERS
# ===========================================================================
def _download_model(filename: str, repo: str, description: str) -> str:
    """Download a file from HuggingFace to MODELS_DIR. Returns full path.
    
    Uses the mirror endpoint directly first (respects HF_ENDPOINT), falling back
    to hf_hub_download only if the direct request fails. This avoids the
    huggingface_hub library silently ignoring the env var in some configurations.
    """
    dest = os.path.join(MODELS_DIR, filename)
    if os.path.exists(dest):
        return dest
    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[SimSwap] Downloading {description} ({filename}) …")

    import requests
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    # Sanitize: ensure no trailing slash, keep scheme
    endpoint = endpoint.rstrip("/")
    if not endpoint.startswith("http"):
        endpoint = "https://hf-mirror.com"
    direct_url = f"{endpoint}/{repo}/resolve/main/{filename}"
    print(f"[SimSwap]  Trying direct mirror URL: {direct_url}")

    try:
        resp = requests.get(direct_url, stream=True, timeout=60)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"[SimSwap]  ✓ {description}")
        return dest
    except Exception as e:
        print(f"[SimSwap]  Direct download failed: {e}; falling back to hf_hub_download")

    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=repo, filename=filename, local_dir=MODELS_DIR)
        print(f"[SimSwap]  ✓ {description}")
        return p
    except Exception as e:
        raise RuntimeError(
            f"Could not download {filename} from {repo}. "
            f"Please set HF_ENDPOINT to a working mirror or download it manually."
        ) from e


# ===========================================================================
#  BISENET FACE PARSING (from SimSwap / face-parsing.PyTorch)
# ===========================================================================
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_chan, out_chan, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_chan, out_chan, stride)
        self.bn1 = nn.BatchNorm2d(out_chan)
        self.conv2 = conv3x3(out_chan, out_chan)
        self.bn2 = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if in_chan != out_chan or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_chan, out_chan, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_chan),
            )

    def forward(self, x):
        residual = self.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(residual))
        shortcut = x if self.downsample is None else self.downsample(x)
        out = self.relu(shortcut + residual)
        return out


def create_layer_basic(in_chan, out_chan, bnum, stride=1):
    layers = [BasicBlock(in_chan, out_chan, stride=stride)]
    for _ in range(bnum - 1):
        layers.append(BasicBlock(out_chan, out_chan, stride=1))
    return nn.Sequential(*layers)


class Resnet18(nn.Module):
    def __init__(self, init_pretrained=False):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = create_layer_basic(64, 64, bnum=2, stride=1)
        self.layer2 = create_layer_basic(64, 128, bnum=2, stride=2)
        self.layer3 = create_layer_basic(128, 256, bnum=2, stride=2)
        self.layer4 = create_layer_basic(256, 512, bnum=2, stride=2)
        if init_pretrained:
            self.init_weight()

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        feat8 = self.layer2(self.layer1(x))
        feat16 = self.layer3(feat8)
        feat32 = self.layer4(feat16)
        return feat8, feat16, feat32

    def init_weight(self):
        import torch.utils.model_zoo as modelzoo
        state_dict = modelzoo.load_url('https://download.pytorch.org/models/resnet18-5c106cde.pth')
        self_state_dict = self.state_dict()
        for k, v in state_dict.items():
            if 'fc' in k:
                continue
            self_state_dict.update({k: v})
        self.load_state_dict(self_state_dict)


class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_chan)
        self.init_weight()

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class BiSeNetOutput(nn.Module):
    def __init__(self, in_chan, mid_chan, n_classes):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, mid_chan, ks=3)
        self.conv_out = nn.Conv2d(mid_chan, n_classes, kernel_size=1, bias=False)
        self.init_weight()

    def forward(self, x):
        return self.conv_out(self.conv(x))

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class AttentionRefinementModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.conv = ConvBNReLU(in_chan, out_chan, ks=3)
        self.conv_atten = nn.Conv2d(out_chan, out_chan, kernel_size=1, bias=False)
        self.bn_atten = nn.BatchNorm2d(out_chan)
        self.sigmoid_atten = nn.Sigmoid()
        self.init_weight()

    def forward(self, x):
        feat = self.conv(x)
        atten = self.sigmoid_atten(self.bn_atten(self.conv_atten(
            F.avg_pool2d(feat, feat.size()[2:]))))
        return torch.mul(feat, atten)

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class ContextPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = Resnet18(init_pretrained=False)
        self.arm16 = AttentionRefinementModule(256, 128)
        self.arm32 = AttentionRefinementModule(512, 128)
        self.conv_head32 = ConvBNReLU(128, 128, ks=3)
        self.conv_head16 = ConvBNReLU(128, 128, ks=3)
        self.conv_avg = ConvBNReLU(512, 128, ks=1)

    def forward(self, x):
        H0, W0 = x.size()[2:]
        feat8, feat16, feat32 = self.resnet(x)
        H32, W32 = feat32.size()[2:]
        avg = self.conv_avg(F.avg_pool2d(feat32, feat32.size()[2:]))
        avg_up = F.interpolate(avg, (H32, W32), mode='nearest')
        feat32_arm = self.arm32(feat32)
        feat32_sum = feat32_arm + avg_up
        feat32_up = self.conv_head32(F.interpolate(feat32_sum, (feat16.size()[2], feat16.size()[3]), mode='nearest'))
        feat16_arm = self.arm16(feat16)
        feat16_sum = feat16_arm + feat32_up
        feat16_up = self.conv_head16(F.interpolate(feat16_sum, (H0 // 8, W0 // 8), mode='nearest'))
        return feat8, feat16_up, feat32_up


class FeatureFusionModule(nn.Module):
    def __init__(self, in_chan, out_chan):
        super().__init__()
        self.convblk = ConvBNReLU(in_chan, out_chan, ks=1)
        self.conv1 = nn.Conv2d(out_chan, out_chan // 4, kernel_size=1, bias=False)
        self.conv2 = nn.Conv2d(out_chan // 4, out_chan, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.init_weight()

    def forward(self, fsp, fcp):
        feat = self.convblk(torch.cat([fsp, fcp], dim=1))
        atten = F.avg_pool2d(feat, feat.size()[2:])
        atten = self.relu(self.conv1(atten))
        atten = self.sigmoid(self.conv2(atten))
        feat_atten = torch.mul(feat, atten)
        return feat_atten + feat

    def init_weight(self):
        for ly in self.children():
            if isinstance(ly, nn.Conv2d):
                nn.init.kaiming_normal_(ly.weight, a=1)
                if ly.bias is not None:
                    nn.init.constant_(ly.bias, 0)


class BiSeNet(nn.Module):
    def __init__(self, n_classes=19):
        super().__init__()
        self.cp = ContextPath()
        self.ffm = FeatureFusionModule(256, 256)
        self.conv_out = BiSeNetOutput(256, 256, n_classes)
        self.conv_out16 = BiSeNetOutput(128, 64, n_classes)
        self.conv_out32 = BiSeNetOutput(128, 64, n_classes)

    def forward(self, x):
        H, W = x.size()[2:]
        feat_res8, feat_cp8, feat_cp16 = self.cp(x)
        feat_fuse = self.ffm(feat_res8, feat_cp8)
        feat_out = self.conv_out(feat_fuse)
        feat_out16 = self.conv_out16(feat_cp8)
        feat_out32 = self.conv_out32(feat_cp16)
        feat_out = F.interpolate(feat_out, (H, W), mode='bilinear', align_corners=True)
        feat_out16 = F.interpolate(feat_out16, (H, W), mode='bilinear', align_corners=True)
        feat_out32 = F.interpolate(feat_out32, (H, W), mode='bilinear', align_corners=True)
        return feat_out, feat_out16, feat_out32


# ---------------------------------------------------------------------------
#  SoftErosion + parsing mask encoder (from SimSwap reverse2original)
# ---------------------------------------------------------------------------
class SoftErosion(nn.Module):
    def __init__(self, kernel_size=17, threshold=0.9, iterations=7):
        super().__init__()
        r = kernel_size // 2
        self.padding = r
        self.iterations = iterations
        self.threshold = threshold
        y_indices, x_indices = torch.meshgrid(
            torch.arange(0., kernel_size), torch.arange(0., kernel_size),
            indexing='ij'
        )
        dist = torch.sqrt((x_indices - r) ** 2 + (y_indices - r) ** 2)
        kernel = dist.max() - dist
        kernel /= kernel.sum()
        kernel = kernel.view(1, 1, *kernel.shape)
        self.register_buffer('weight', kernel)

    def forward(self, x):
        x = x.float()
        for _ in range(self.iterations - 1):
            x = torch.min(x, F.conv2d(x, weight=self.weight, groups=x.shape[1], padding=self.padding))
        x = F.conv2d(x, weight=self.weight, groups=x.shape[1], padding=self.padding)
        mask = x >= self.threshold
        x[mask] = 1.0
        x[~mask] /= x[~mask].max() if x[~mask].numel() > 0 else 1.0
        return x, mask


def encode_segmentation_rgb(segmentation, no_neck=True):
    """Convert BiSeNet parsing label map to face/mouth masks."""
    parse = segmentation
    face_part_ids = [1, 2, 3, 4, 5, 6, 10, 12, 13] if no_neck else \
                    [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14]
    mouth_id = 11
    face_map = np.zeros(parse.shape[:2], dtype=np.float32)
    mouth_map = np.zeros(parse.shape[:2], dtype=np.float32)
    for valid_id in face_part_ids:
        face_map[parse == valid_id] = 255.0
    mouth_map[parse == mouth_id] = 255.0
    return np.stack([face_map, mouth_map], axis=2)


def postprocess(swapped_face, target, target_mask, smooth_mask):
    """Blend swapped face into original target crop using face-parsing mask."""
    device = smooth_mask.weight.device
    mask_tensor = torch.from_numpy(target_mask.copy().transpose((2, 0, 1))).float().mul_(1 / 255.0).to(device)
    face_mask_tensor = mask_tensor[0] + mask_tensor[1]
    soft_face_mask_tensor, _ = smooth_mask(face_mask_tensor.unsqueeze_(0).unsqueeze_(0))
    soft_face_mask_tensor.squeeze_()
    soft_face_mask = soft_face_mask_tensor.cpu().numpy()
    soft_face_mask = soft_face_mask[:, :, np.newaxis]
    result = swapped_face * soft_face_mask + target * (1 - soft_face_mask)
    result = result[:, :, ::-1]
    return result


def color_transfer_masked(swapped, target, mask, strength=0.8):
    """
    Match the swapped face color to the target face inside the face mask.
    Done in YUV space so that:
      - Y (luminance) gets full mean/std matching
      - U/V (chrominance) only get a mean shift, preserving texture
    This is much more stable than RGB mean/std matching and avoids green/pink casts.
    """
    if mask.ndim == 3:
        mask = np.clip(mask[:, :, 0:1] + mask[:, :, 1:2], 0, 255)
    binary_mask = (mask.squeeze() > 127)
    if binary_mask.sum() < 50:
        return swapped

    swapped_u8 = (swapped * 255).clip(0, 255).astype(np.uint8)
    target_u8 = (target * 255).clip(0, 255).astype(np.uint8)
    swapped_yuv = cv2.cvtColor(swapped_u8, cv2.COLOR_RGB2YUV).astype(np.float32)
    target_yuv = cv2.cvtColor(target_u8, cv2.COLOR_RGB2YUV).astype(np.float32)

    out_yuv = swapped_yuv.copy()
    for c in range(3):
        s = swapped_yuv[..., c]
        t = target_yuv[..., c]
        s_mean = s[binary_mask].mean()
        t_mean = t[binary_mask].mean()
        if c == 0:
            # Y channel: match both mean and std (brightness/contrast)
            s_std = s[binary_mask].std() + 1e-6
            t_std = t[binary_mask].std() + 1e-6
            matched = (s - s_mean) / s_std * t_std + t_mean
        else:
            # U/V channels: only shift mean (color cast correction), keep std
            matched = s - s_mean + t_mean
        out_yuv[..., c] = s + (matched - s) * strength

    out_yuv = out_yuv.clip(0, 255).astype(np.uint8)
    out_rgb = cv2.cvtColor(out_yuv, cv2.COLOR_YUV2RGB).astype(np.float32) / 255.0
    return out_rgb


def color_transfer_global(swapped, target, strength=0.8):
    """Global color transfer for the square-mask fallback path, done in YUV space."""
    swapped_u8 = (swapped * 255).clip(0, 255).astype(np.uint8)
    target_u8 = (target * 255).clip(0, 255).astype(np.uint8)
    swapped_yuv = cv2.cvtColor(swapped_u8, cv2.COLOR_RGB2YUV).astype(np.float32)
    target_yuv = cv2.cvtColor(target_u8, cv2.COLOR_RGB2YUV).astype(np.float32)

    out_yuv = swapped_yuv.copy()
    for c in range(3):
        s = swapped_yuv[..., c]
        t = target_yuv[..., c]
        s_mean = s.mean()
        t_mean = t.mean()
        if c == 0:
            s_std = s.std() + 1e-6
            t_std = t.std() + 1e-6
            matched = (s - s_mean) / s_std * t_std + t_mean
        else:
            matched = s - s_mean + t_mean
        out_yuv[..., c] = s + (matched - s) * strength

    out_yuv = out_yuv.clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(out_yuv, cv2.COLOR_YUV2RGB).astype(np.float32) / 255.0


def parse_mask_from_crop(parsing_model, crop_bgr: np.ndarray, crop_size: int):
    """
    Run BiSeNet on an aligned crop and return a face/mouth mask of size
    (crop_size, crop_size, 2) in [0,255].
    """
    # BiSeNet expects 512x512 RGB with ImageNet normalization (SimSwap SpecificNorm)
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    img_tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    img_tensor = img_tensor.to(parsing_model.device)

    # ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(1, 3, 1, 1)
    img_tensor = (img_tensor - mean) / std

    with torch.no_grad():
        out, _, _ = parsing_model(img_tensor)
    parsing = out.squeeze(0).detach().cpu().numpy().argmax(0)
    mask_512 = encode_segmentation_rgb(parsing)
    mask_crop = cv2.resize(mask_512, (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    return mask_crop


def _make_square_mask(crop_size: int, mat_rev: np.ndarray, h: int, w: int) -> np.ndarray:
    """Build the original SimSwap white-square blend mask (eroded + blurred)."""
    white = np.full((crop_size, crop_size), 255, dtype=np.float32)
    img_white_warped = cv2.warpAffine(white, mat_rev, (w, h),
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    img_white_warped[img_white_warped > 20] = 255
    mask = img_white_warped
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8), iterations=1)
    mask = cv2.GaussianBlur(mask, (101, 101), 0)
    return (mask.astype(np.float32) / 255.0)[..., np.newaxis]


# ===========================================================================
#  FACE ALIGNMENT (canonical 5-point landmarks scaled to target size)
# ===========================================================================
def _get_arcface_template(size: int) -> np.ndarray:
    ref = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float64)
    return ref * (size / 112.0)


def _similarity_transform(src_pts: np.ndarray, dst_pts: np.ndarray):
    M, _ = cv2.estimateAffinePartial2D(
        src_pts.astype(np.float64),
        dst_pts.astype(np.float64),
        method=cv2.LMEDS,
    )
    return M


def _detect_and_align(app, img_bgr: np.ndarray, crop_size: int):
    faces = app.get(img_bgr)
    if not faces:
        return [], [], []
    template = _get_arcface_template(crop_size)
    crops, M_list, face_list = [], [], []
    for face in sorted(faces, key=lambda f: f.det_score, reverse=True):
        M = _similarity_transform(face.kps, template)
        if M is None:
            continue
        aligned = cv2.warpAffine(img_bgr, M, (crop_size, crop_size), borderValue=0.0)
        crops.append(aligned)
        M_list.append(M)
        face_list.append(face)
    return crops, M_list, face_list


# ===========================================================================
#  COMFYUI NODE
# ===========================================================================
class SimSwapFaceSwap:
    CATEGORY = "SimSwap"
    FUNCTION = "swap"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("swapped_image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image": ("IMAGE", {"tooltip": "Identity source face"}),
                "target_image": ("IMAGE", {"tooltip": "Face(s) to be replaced"}),
                "model_size": (["256", "512"], {"default": "256"}),
                "use_face_parsing": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use BiSeNet face-parsing mask for hairline-aware blending"
                }),
                "color_transfer": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Match swapped face mean/std to target face for better skin-tone consistency"
                }),
            },
        }

    # ---- Lazy model loader ------------------------------------------------
    def _load_models(self, model_size: str, use_face_parsing: bool):
        global _MODEL_CACHE
        if _MODEL_CACHE[model_size] is not None and (not use_face_parsing or _MODEL_CACHE["parsing_model"] is not None):
            return _MODEL_CACHE

        sess_options = ort.SessionOptions()
        sess_options.enable_mem_pattern = False
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if ort.get_device() == "GPU" else
            ["CPUExecutionProvider"]
        )

        model_file = {"256": "simswap_256.onnx", "512": "simswap_512_unoff.onnx"}[model_size]
        simswap_path = _download_model(model_file, HF_ONNX_REPO, f"SimSwap {model_size} generator")
        simswap_sess = ort.InferenceSession(simswap_path, sess_options, providers=providers)

        arcface_path = os.path.join(MODELS_DIR, "simswap_arcface_model.onnx")
        arcface_sess = (
            ort.InferenceSession(arcface_path, sess_options, providers=providers)
            if os.path.exists(arcface_path) else None
        )
        if arcface_sess is None:
            print("[SimSwap] simswap_arcface_model.onnx not found; using insightface embedding fallback")

        from insightface.app import FaceAnalysis
        app = FaceAnalysis(
            name="buffalo_l",
            root=os.path.join(folder_paths.models_dir, "insightface"),
            providers=providers,
        )
        app.prepare(ctx_id=0, det_size=(640, 640))

        _MODEL_CACHE[model_size] = simswap_sess
        _MODEL_CACHE["arcface_sess"] = arcface_sess
        _MODEL_CACHE["app"] = app

        if use_face_parsing and _MODEL_CACHE["parsing_model"] is None:
            parse_path = _download_model(HF_PARSING_FILE, HF_PARSING_REPO, "BiSeNet face parsing")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            pmodel = BiSeNet(n_classes=19).to(device)
            pmodel.load_state_dict(torch.load(parse_path, map_location=device, weights_only=True))
            pmodel.eval()
            pmodel.device = device
            _MODEL_CACHE["parsing_model"] = pmodel

        return _MODEL_CACHE

    # ---- Image format helpers --------------------------------------------
    def _comfy_to_bgr(self, comfy_img) -> np.ndarray:
        img = comfy_img[0].cpu().numpy()
        img = (img * 255).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _bgr_to_comfy(bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = np.ascontiguousarray(rgb.astype(np.float32) / 255.0)
        return torch.from_numpy(t).unsqueeze(0)

    # ---- ArcFace embedding (SimSwap's official ONNX) ----------------------
    def _get_arcface_embedding(self, arcface_sess, face_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        rgb_112 = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_LINEAR)
        inp = rgb_112.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = (inp - mean) / std
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]
        emb, = arcface_sess.run(None, {"input": inp})
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return emb / norm

    # ---- MAIN ENTRY POINT ------------------------------------------------
    def swap(self, source_image, target_image, model_size="256", use_face_parsing=True, color_transfer=True):
        models = self._load_models(model_size, use_face_parsing)
        simswap_sess = models[model_size]
        arcface_sess = models["arcface_sess"]
        app = models["app"]
        pmodel = models["parsing_model"] if use_face_parsing else None

        CROP = int(model_size)
        smooth_mask = SoftErosion(kernel_size=17, threshold=0.9, iterations=7).to(pmodel.device if pmodel else "cpu")

        src_bgr = self._comfy_to_bgr(source_image)
        src_crops, _, _ = _detect_and_align(app, src_bgr, CROP)
        if not src_crops:
            raise RuntimeError("No face detected in source image!")

        if arcface_sess is not None:
            latent_id = self._get_arcface_embedding(arcface_sess, src_crops[0])
        else:
            src_faces = app.get(src_bgr)
            src_face = sorted(src_faces, key=lambda f: f.det_score, reverse=True)[0]
            latent_id = src_face.normed_embedding[np.newaxis, ...].astype(np.float32)

        tgt_batch = target_image.shape[0]
        out_frames = []
        for b in range(tgt_batch):
            tgt_bgr = self._comfy_to_bgr(target_image[b:b + 1])
            tgt_crops, tgt_M, tgt_faces = _detect_and_align(app, tgt_bgr, CROP)
            if not tgt_crops:
                out_frames.append(target_image[b:b + 1])
                continue

            swap_results = []
            for crop_bgr in tgt_crops:
                rgb = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
                inp = (rgb - 0.5) / 0.5
                inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]
                swapped_np, = simswap_sess.run(None, {"input": inp, "onnx::Gemm_1": latent_id})
                # The ONNX model already includes (tanh+1)/2 -> outputs [0, 1]
                swap_results.append(swapped_np.clip(0, 1)[0])

            result_bgr = tgt_bgr.copy().astype(np.float32)
            for swapped, mat, crop_bgr in zip(swap_results, tgt_M, tgt_crops):
                swapped_rgb = np.transpose(swapped.clip(0, 1), (1, 2, 0))
                mat_rev = cv2.invertAffineTransform(mat)
                h, w = tgt_bgr.shape[:2]

                if use_face_parsing and pmodel is not None:
                    # ---------------------------------------------------------
                    #  Face-parsing aware blending
                    #  1. swapped face + original target crop → face mask blend
                    #  2. build a smooth face-shaped mask
                    #  3. warp both back to original coordinates
                    #  4. use the face-shaped mask for final paste (no white square)
                    # ---------------------------------------------------------
                    target_rgb = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
                    mask_crop = parse_mask_from_crop(pmodel, crop_bgr, CROP)
                    print(f"[SimSwap DEBUG] mask_crop sum={mask_crop.sum():.0f}, shape={mask_crop.shape}, using_face_parsing={mask_crop.sum() >= 5000}")

                    if mask_crop.sum() >= 5000:  # enough face area
                        if color_transfer:
                            swapped_rgb = color_transfer_masked(swapped_rgb, target_rgb, mask_crop)
                        blended_bgr = postprocess(swapped_rgb, target_rgb, mask_crop, smooth_mask)
                        blended_bgr = (blended_bgr * 255).clip(0, 255).astype(np.uint8)

                        # Soft face mask, already in [0,1]
                        combined_mask = np.clip(mask_crop[:, :, 0] + mask_crop[:, :, 1], 0, 255).astype(np.float32) / 255.0
                        combined_mask_t = torch.from_numpy(combined_mask).to(smooth_mask.weight.device).unsqueeze(0).unsqueeze(0)
                        with torch.no_grad():
                            soft_mask_crop, _ = smooth_mask(combined_mask_t)
                        soft_mask_crop = soft_mask_crop.squeeze().cpu().numpy()

                        # Warp both to original coordinates
                        warped = cv2.warpAffine(blended_bgr, mat_rev, (w, h),
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        warped_soft_mask = cv2.warpAffine(soft_mask_crop, mat_rev, (w, h),
                                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        warped_soft_mask = np.clip(warped_soft_mask, 0, 1)
                        mask = warped_soft_mask[..., np.newaxis]

                        # DEBUG
                        debug_dir = os.path.join(MODELS_DIR, "debug")
                        os.makedirs(debug_dir, exist_ok=True)
                        cv2.imwrite(os.path.join(debug_dir, "debug_mask_crop.png"), mask_crop[..., 0].astype(np.uint8))
                        cv2.imwrite(os.path.join(debug_dir, "debug_blended_bgr.png"), blended_bgr)
                        cv2.imwrite(os.path.join(debug_dir, "debug_final_mask.png"), (warped_soft_mask * 255).astype(np.uint8))
                    else:
                        print("[SimSwap DEBUG] face parsing mask too small, falling back to square mask")
                        if color_transfer:
                            swapped_rgb = color_transfer_global(swapped_rgb, target_rgb)
                        swapped_bgr = (swapped_rgb[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)
                        warped = cv2.warpAffine(swapped_bgr, mat_rev, (w, h),
                                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                        mask = _make_square_mask(CROP, mat_rev, h, w)
                else:
                    target_rgb = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
                    if color_transfer:
                        swapped_rgb = color_transfer_global(swapped_rgb, target_rgb)
                    swapped_bgr = (swapped_rgb[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)
                    warped = cv2.warpAffine(swapped_bgr, mat_rev, (w, h),
                                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    mask = _make_square_mask(CROP, mat_rev, h, w)

                result_bgr = mask * warped.astype(np.float32) + (1 - mask) * result_bgr

            result_bgr = result_bgr.clip(0, 255).astype(np.uint8)
            out_frames.append(self._bgr_to_comfy(result_bgr))

        return (torch.cat(out_frames, dim=0),)


NODE_CLASS_MAPPINGS = {"SimSwapFaceSwap": SimSwapFaceSwap}
NODE_DISPLAY_NAME_MAPPINGS = {"SimSwapFaceSwap": "SimSwap Face-Swap"}
