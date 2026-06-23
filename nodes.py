import os
import cv2
import numpy as np
import torch
import onnxruntime as ort
import folder_paths

script_directory = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(folder_paths.models_dir, "simswap")

# ---------------------------------------------------------------------------
#  Global model cache (loaded once, reused across invocations)
# ---------------------------------------------------------------------------
_MODEL_CACHE = {
    "256": None,    # simswap_256.onnx session
    "512": None,    # simswap_512_unoff.onnx session
    "arcface_sess": None,
    "app": None,
}

HF_REPO = "netrunner-exe/Insight-Swap-models-onnx"
HF_MIRROR = "https://hf-mirror.com"


# ===========================================================================
#  HELPER: download file from HuggingFace (with mirror fallback)
# ===========================================================================
def _download_model(filename: str, description: str) -> str:
    """Download model file to MODELS_DIR if not already present. Returns full path."""
    dest = os.path.join(MODELS_DIR, filename)
    if os.path.exists(dest):
        return dest

    os.makedirs(MODELS_DIR, exist_ok=True)
    print(f"[SimSwap] Downloading {description} ({filename}) …")

    # Try hf_hub first (works if HF_ENDPOINT is configured to mirror)
    try:
        from huggingface_hub import hf_hub_download
        try:
            p = hf_hub_download(
                repo_id=HF_REPO,
                filename=filename,
                local_dir=MODELS_DIR,
            )
            print(f"[SimSwap]  ✓ {description}")
            return p
        except Exception:
            pass
    except ImportError:
        pass

    # Fallback: direct mirror download
    import requests
    url = f"{HF_MIRROR}/{HF_REPO}/resolve/main/{filename}"
    print(f"[SimSwap]  (trying mirror: {url})")
    resp = requests.get(url, stream=True, timeout=600)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
    print(f"[SimSwap]  ✓ {description}")
    return dest


# ===========================================================================
#  FACE ALIGNMENT (canonical 5-point landmarks scaled to target size)
# ===========================================================================
def _get_arcface_template(size: int) -> np.ndarray:
    """Canonical 5-point landmarks for ArcFace, scaled to `size`."""
    ref = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float64)
    scale = size / 112.0
    return ref * scale


def _similarity_transform(src_pts: np.ndarray, dst_pts: np.ndarray):
    M, _ = cv2.estimateAffinePartial2D(
        src_pts.astype(np.float64),
        dst_pts.astype(np.float64),
        method=cv2.LMEDS,
    )
    return M


def _detect_and_align(app, img_bgr: np.ndarray, crop_size: int):
    """Detect faces, align to `crop_size`, return (crops, M_list, faces)."""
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
                "source_image": ("IMAGE", {
                    "tooltip": "The face whose identity will be transferred"
                }),
                "target_image": ("IMAGE", {
                    "tooltip": "The face(s) that will be replaced"
                }),
                "model_size": (["256", "512"], {
                    "default": "256",
                    "tooltip": "Model resolution (512 = experimental, may not work)"
                }),
            },
        }

    # ---- Model loading (lazy singleton) ---------------------------------
    def _load_models(self, model_size: str):
        global _MODEL_CACHE
        if _MODEL_CACHE[model_size] is not None:
            return _MODEL_CACHE

        sess_options = ort.SessionOptions()
        sess_options.enable_mem_pattern = False
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if ort.get_device() == "GPU"
            else ["CPUExecutionProvider"]
        )

        # ---- Download / load SimSwap ONNX ----
        model_file = {"256": "simswap_256.onnx", "512": "simswap_512_unoff.onnx"}[model_size]
        simswap_path = _download_model(model_file, f"SimSwap {model_size} generator")
        simswap_sess = ort.InferenceSession(simswap_path, sess_options, providers=providers)

        # ---- Load SimSwap's ArcFace ONNX (from same HF repo) ----
        arcface_path = os.path.join(MODELS_DIR, "simswap_arcface_model.onnx")
        if os.path.exists(arcface_path):
            arcface_sess = ort.InferenceSession(arcface_path, sess_options, providers=providers)
        else:
            arcface_sess = None
            print("[SimSwap] simswap_arcface_model.onnx not found at", arcface_path)

        # ---- InsightFace face detector ----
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
        return _MODEL_CACHE

    # ---- Image format helpers -------------------------------------------
    def _comfy_to_bgr(self, comfy_img) -> np.ndarray:
        """Convert (1, H, W, 3) float [0,1] RGB → (H, W, 3) uint8 BGR."""
        img = comfy_img[0].cpu().numpy()
        img = (img * 255).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _bgr_to_comfy(bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = np.ascontiguousarray(rgb.astype(np.float32) / 255.0)
        return torch.from_numpy(t).unsqueeze(0)

    # ---- ArcFace embedding (SimSwap's official model, ImageNet norm, NCHW) ----
    def _get_arcface_embedding(self, arcface_sess, face_bgr: np.ndarray) -> np.ndarray:
        """Aligned BGR face (H,W,3) uint8 → (1,512) float32 L2-normalized embedding."""
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        rgb_112 = cv2.resize(rgb, (112, 112), interpolation=cv2.INTER_LINEAR)

        inp = rgb_112.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = (inp - mean) / std
        inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]  # (1,3,112,112)

        emb, = arcface_sess.run(None, {"input": inp})
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return emb / norm

    # ---- MAIN ENTRY POINT -----------------------------------------------
    def swap(self, source_image, target_image, model_size="512"):
        models = self._load_models(model_size)
        simswap_sess = models[model_size]
        arcface_sess = models["arcface_sess"]
        app = models["app"]

        CROP = int(model_size)

        # Use the first source frame's face as identity for all target frames
        src_bgr = self._comfy_to_bgr(source_image)
        src_crops, _, _ = _detect_and_align(app, src_bgr, CROP)
        if not src_crops:
            raise RuntimeError("No face detected in source image!")

        # Extract 512-d embedding using SimSwap's official ArcFace ONNX
        if arcface_sess is not None:
            latent_id = self._get_arcface_embedding(arcface_sess, src_crops[0])
        else:
            # Fallback: insightface buffalo_l embedding
            src_faces = app.get(src_bgr)
            src_face = sorted(src_faces, key=lambda f: f.det_score, reverse=True)[0]
            latent_id = src_face.normed_embedding[np.newaxis, ...].astype(np.float32)

        # Process each target frame
        tgt_batch = target_image.shape[0]
        out_frames = []
        for b in range(tgt_batch):
            # Single frame: (1, H, W, 3) → BGR numpy
            tgt_bgr = self._comfy_to_bgr(target_image[b:b + 1])

            # Detect and align target faces
            tgt_crops, tgt_M, tgt_faces = _detect_and_align(app, tgt_bgr, CROP)
            if not tgt_crops:
                # No face → pass through original
                out_frames.append(target_image[b:b + 1])
                continue

            swap_results = []

            for crop_bgr in tgt_crops:
                # [-1,1] input normalization (SimSwap standard)
                rgb = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
                inp = (rgb - 0.5) / 0.5                     # [0,1] → [-1,1]
                inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]

                swapped_np, = simswap_sess.run(
                    None, {"input": inp, "onnx::Gemm_1": latent_id}
                )
                # ONNX already outputs [0,1] (model includes (tanh+1)/2 postproc)
                swapped_np = swapped_np.clip(0, 1)
                swap_results.append(swapped_np[0])

            # Alpha blend: warp swapped face back and blend with mask
            result_bgr = tgt_bgr.copy().astype(np.float32)
            for swapped, mat, face in zip(swap_results, tgt_M, tgt_faces):
                # ONNX output (3,CROP,CROP) → (CROP,CROP,3) → BGR uint8
                swapped_rgb = np.transpose(swapped.clip(0, 1), (1, 2, 0))
                swapped_bgr = (swapped_rgb[:, :, ::-1] * 255).clip(0, 255).astype(np.uint8)

                # Inverse affine: warped face back to original coordinates
                mat_rev = cv2.invertAffineTransform(mat)
                h, w = tgt_bgr.shape[:2]
                warped = cv2.warpAffine(swapped_bgr, mat_rev, (w, h),
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)

                # Warp a white square to get valid face region (ReActor approach)
                white = np.full((CROP, CROP), 255, dtype=np.float32)
                img_white_warped = cv2.warpAffine(white, mat_rev, (w, h),
                                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                img_white_warped[img_white_warped > 20] = 255
                mask = img_white_warped

                # Dynamic kernel sizes based on actual mask area
                mask_inds = np.where(mask == 255)
                if len(mask_inds[0]) > 0:
                    mask_h = mask_inds[0].max() - mask_inds[0].min()
                    mask_w = mask_inds[1].max() - mask_inds[1].min()
                    mask_size = int(np.sqrt(mask_h * mask_w))

                    # Erode: shrink mask inward (removes crop edge)
                    k_erode = max(mask_size // 10, 10)
                    mask = cv2.erode(mask, np.ones((k_erode, k_erode), np.uint8), iterations=1)

                    # Blur: feather the edge
                    k_blur = max(mask_size // 20, 5)
                    blur_size = (k_blur * 2 + 1, k_blur * 2 + 1)
                    mask = cv2.GaussianBlur(mask, blur_size, 0)

                mask = mask.astype(np.float32) / 255.0
                mask = mask[..., np.newaxis]

                # Color transfer: mask-weighted mean/std matching
                warped_f = warped.astype(np.float32)
                m = mask.squeeze()
                if m.sum() > 100:
                    for c in range(3):
                        wv = warped_f[:, :, c]
                        tv = result_bgr[:, :, c]
                        w_mean = (wv * m).sum() / m.sum()
                        t_mean = (tv * m).sum() / m.sum()
                        w_std = np.sqrt(((wv - w_mean) ** 2 * m).sum() / m.sum())
                        t_std = np.sqrt(((tv - t_mean) ** 2 * m).sum() / m.sum())
                        if w_std > 1.0 and t_std > 1.0:
                            scale = t_std / w_std
                            warped_f[:, :, c] = (warped_f[:, :, c] - w_mean) * scale + t_mean
                    warped_f = np.clip(warped_f, 0, 255)

                # Alpha blend: result = mask * swapped + (1-mask) * result
                result_bgr = mask * warped_f + (1 - mask) * result_bgr

            result_bgr = result_bgr.clip(0, 255).astype(np.uint8)
            out_frames.append(self._bgr_to_comfy(result_bgr))

        # Stack all frames back into a batch
        return (torch.cat(out_frames, dim=0),)


# ---- Helper: convert BGR numpy → (1, 3, H, W) torch tensor -----------------
def _bgr_to_tensor(bgr_np: np.ndarray) -> torch.Tensor:
    """Convert (H, W, 3) BGR uint8 → (1, 3, H, W) float32 [0,1] tensor."""
    rgb = cv2.cvtColor(bgr_np, cv2.COLOR_BGR2RGB)
    t = np.ascontiguousarray(rgb.astype(np.float32) / 255.0)
    t = np.transpose(t, (2, 0, 1))
    return torch.from_numpy(t).unsqueeze(0)


# ===========================================================================
NODE_CLASS_MAPPINGS = {"SimSwapFaceSwap": SimSwapFaceSwap}
NODE_DISPLAY_NAME_MAPPINGS = {"SimSwapFaceSwap": "SimSwap Face-Swap"}
