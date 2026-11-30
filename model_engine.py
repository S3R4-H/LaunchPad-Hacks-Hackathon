"""
Step 1B: Florina — MobileNetV2 Model Inference Engine (model_engine.py)

Loads our fine-tuned 'models/mobilenetv2_flowers102.keras' model and runs Top-K predictions.
Supports Dual Execution Modes:
  1. Native TensorFlow/Keras mode (when `tensorflow` is installed, e.g., Cloud / Python 3.11-3.12).
  2. Pure NumPy + PyTables HDF5 Graph Engine (for local Python 3.14 environments where
     official TensorFlow pip wheels are not yet released), executing the exact 154-layer
     MobileNetV2 architecture and trained weights directly from `mobilenetv2_flowers102.keras`.
"""

import json
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image


def to_snake(class_name: str) -> str:
    mapping = {
        "Conv2D": "conv2d",
        "DepthwiseConv2D": "depthwise_conv2d",
        "BatchNormalization": "batch_normalization",
        "ZeroPadding2D": "zero_padding2d",
        "ReLU": "re_lu",
        "InputLayer": "input_layer",
        "Add": "add",
    }
    return mapping.get(class_name, class_name.lower())


ROOT_DIR = Path(__file__).resolve().parent


class FlorinaClassifierEngine:
    def __init__(
        self,
        model_path: str | Path = ROOT_DIR / "models" / "mobilenetv3_flowers102_320.keras",
        db_path: str | Path = ROOT_DIR / "data" / "flowers_102_verified.json",
    ):
        self.model_path = Path(model_path)
        self.db_path = Path(db_path)

        with open(self.db_path, "r", encoding="utf-8") as f:
            self.flowers_db = json.load(f)
        self.flowers_by_id = {item["class_id"]: item for item in self.flowers_db}

        self.tf_model = None
        self.sub_layers = []
        self.weights = {}
        self.dense_kernel = None
        self.dense_bias = None
        self.backend_name = ""

        self.img_size = 224
        self._load_engine()

    def _load_engine(self):
        try:
            import tensorflow as tf  # type: ignore

            self.tf_model = tf.keras.models.load_model(str(self.model_path))
            in_shape = self.tf_model.input_shape
            if in_shape and len(in_shape) >= 3 and in_shape[1]:
                self.img_size = int(in_shape[1])
            self.backend_name = f"TensorFlow/Keras ({tf.__version__}, {self.img_size}x{self.img_size})"
            return
        except ImportError:
            pass

        # Fallback for Python 3.14: Load exact Keras 3 graph + HDF5 weights via PyTables & NumPy
        import tables  # type: ignore

        with zipfile.ZipFile(self.model_path, "r") as z:
            cfg = json.loads(z.read("config.json").decode("utf-8"))
            h5_bytes = z.read("model.weights.h5")

        in_batch_shape = cfg["config"]["layers"][0]["config"].get("batch_shape")
        if in_batch_shape and len(in_batch_shape) >= 3 and in_batch_shape[1]:
            self.img_size = int(in_batch_shape[1])

        backbone_cfg = cfg["config"]["layers"][2]
        backbone_name = backbone_cfg["config"].get("name", "MobileNet")
        self.sub_layers = backbone_cfg["config"]["layers"]
        counts = {}

        with tempfile.NamedTemporaryFile(suffix=".h5") as tmp:
            tmp.write(h5_bytes)
            tmp.flush()
            h5 = tables.open_file(tmp.name, mode="r")

            for sl in self.sub_layers:
                cname = sl["class_name"]
                lname = sl["name"]
                idx = counts.get(cname, 0)
                counts[cname] = idx + 1
                h5_group = to_snake(cname) if idx == 0 else f"{to_snake(cname)}_{idx}"
                base_path = f"/layers/functional/layers/{h5_group}/vars"

                if cname in ("Conv2D", "DepthwiseConv2D"):
                    w_list = [np.array(h5.get_node(f"{base_path}/0").read(), dtype=np.float32)]
                    if f"{base_path}/1" in h5:
                        w_list.append(np.array(h5.get_node(f"{base_path}/1").read(), dtype=np.float32))
                    self.weights[lname] = w_list
                elif cname == "BatchNormalization":
                    self.weights[lname] = [
                        np.array(h5.get_node(f"{base_path}/{i}").read(), dtype=np.float32)
                        for i in range(4)
                    ]

            self.dense_kernel = np.array(
                h5.get_node("/layers/dense/vars/0").read(), dtype=np.float32
            )
            self.dense_bias = np.array(
                h5.get_node("/layers/dense/vars/1").read(), dtype=np.float32
            )
            h5.close()

        self.backend_name = f"Direct Keras-HDF5 NumPy Engine ({backbone_name} {self.img_size}x{self.img_size}, Python 3.14)"

    @staticmethod
    def tf_bilinear_resize(img_arr: np.ndarray, out_h: int = 224, out_w: int = 224) -> np.ndarray:
        """Exact NumPy equivalent of tf.image.resize(..., (out_h, out_w), method='bilinear', antialias=False)."""
        h, w, _ = img_arr.shape
        scale_y = h / out_h
        scale_x = w / out_w
        grid_y = np.clip((np.arange(out_h, dtype=np.float32) + 0.5) * scale_y - 0.5, 0, h - 1)
        grid_x = np.clip((np.arange(out_w, dtype=np.float32) + 0.5) * scale_x - 0.5, 0, w - 1)
        y0 = np.floor(grid_y).astype(np.int32)
        x0 = np.floor(grid_x).astype(np.int32)
        y1 = np.minimum(y0 + 1, h - 1)
        x1 = np.minimum(x0 + 1, w - 1)
        ly = (grid_y - y0)[:, None, None]
        lx = (grid_x - x0)[None, :, None]
        top = img_arr[y0][:, x0] * (1.0 - lx) + img_arr[y0][:, x1] * lx
        bot = img_arr[y1][:, x0] * (1.0 - lx) + img_arr[y1][:, x1] * lx
        return top * (1.0 - ly) + bot * ly

    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """Resizes image to self.img_size RGB using exact TF bilinear interpolation and scales to [-1.0, 1.0]."""
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        resized = self.tf_bilinear_resize(arr, self.img_size, self.img_size)
        return (resized / 127.5) - 1.0

    def preprocess_crops(self, image: Image.Image) -> list[np.ndarray]:
        """Generates 3-view Multi-Crop TTA inputs (Full + Horizontal Flip + Center Square)."""
        arr = np.asarray(image.convert("RGB"), dtype=np.float32)
        h, w, _ = arr.shape
        sz = self.img_size
        full = (self.tf_bilinear_resize(arr, sz, sz) / 127.5) - 1.0
        flip = full[:, ::-1, :]
        crops = [full, flip]

        side = min(h, w)
        if max(h, w) / max(side, 1) > 1.05:
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            center_sq = arr[y0 : y0 + side, x0 : x0 + side]
        else:
            s = int(side * 0.88)
            y0 = (h - s) // 2
            x0 = (w - s) // 2
            center_sq = arr[y0 : y0 + s, x0 : x0 + s]
        crops.append((self.tf_bilinear_resize(center_sq, sz, sz) / 127.5) - 1.0)

        return crops

    @staticmethod
    def _resolve_inputs(inbound_node: dict, tensors: dict) -> list:
        """Resolves Keras 3 inbound_nodes args (supporting tensor dicts, lists, and scalar constants)."""
        raw_args = inbound_node["args"]
        items = raw_args[0] if (len(raw_args) == 1 and isinstance(raw_args[0], list)) else raw_args
        resolved = []
        for item in items:
            if isinstance(item, dict) and "config" in item and "keras_history" in item["config"]:
                resolved.append(tensors[item["config"]["keras_history"][0]])
            else:
                resolved.append(np.float32(item))
        return resolved

    def _forward_numpy(self, x_input: np.ndarray) -> np.ndarray:
        """Executes the exact MobileNetV2 / MobileNetV3Large graph + Dense(102) head in NumPy."""
        tensors = {}

        for sl in self.sub_layers:
            cname = sl["class_name"]
            lname = sl["name"]
            lcfg = sl["config"]

            if cname == "InputLayer":
                tensors[lname] = x_input
                continue

            ins = self._resolve_inputs(sl["inbound_nodes"][0], tensors)
            x = ins[0]

            if cname == "ZeroPadding2D":
                pad_h, pad_w = lcfg["padding"]
                out = np.pad(
                    x,
                    ((pad_h[0], pad_h[1]), (pad_w[0], pad_w[1]), (0, 0)),
                    mode="constant",
                )

            elif cname == "Conv2D":
                w_list = self.weights[lname]
                kernel = w_list[0]  # (kh, kw, cin, cout)
                kh, kw, _, cout = kernel.shape
                sh, sw = lcfg["strides"]
                if kh == 1 and kw == 1 and sh == 1 and sw == 1:
                    out = x @ kernel[0, 0]
                else:
                    if lcfg["padding"] == "same":
                        h, w, _ = x.shape
                        out_h = (h + sh - 1) // sh
                        out_w = (w + sw - 1) // sw
                        pad_h = max((out_h - 1) * sh + kh - h, 0)
                        pad_w = max((out_w - 1) * sw + kw - w, 0)
                        x = np.pad(
                            x,
                            (
                                (pad_h // 2, pad_h - pad_h // 2),
                                (pad_w // 2, pad_w - pad_w // 2),
                                (0, 0),
                            ),
                            mode="constant",
                        )
                    h_p, w_p, _ = x.shape
                    out_h = (h_p - kh) // sh + 1
                    out_w = (w_p - kw) // sw + 1
                    out = np.zeros((out_h, out_w, cout), dtype=np.float32)
                    for i in range(kh):
                        for j in range(kw):
                            patch = x[i : i + out_h * sh : sh, j : j + out_w * sw : sw, :]
                            out += patch @ kernel[i, j]
                if len(w_list) > 1:
                    out = out + w_list[1]

            elif cname == "DepthwiseConv2D":
                kernel = self.weights[lname][0]  # (kh, kw, C, 1)
                kh, kw, channels, _ = kernel.shape
                sh, sw = lcfg["strides"]
                if lcfg["padding"] == "same":
                    h, w, _ = x.shape
                    out_h = (h + sh - 1) // sh
                    out_w = (w + sw - 1) // sw
                    pad_h = max((out_h - 1) * sh + kh - h, 0)
                    pad_w = max((out_w - 1) * sw + kw - w, 0)
                    x = np.pad(
                        x,
                        (
                            (pad_h // 2, pad_h - pad_h // 2),
                            (pad_w // 2, pad_w - pad_w // 2),
                            (0, 0),
                        ),
                        mode="constant",
                    )
                h_p, w_p, _ = x.shape
                out_h = (h_p - kh) // sh + 1
                out_w = (w_p - kw) // sw + 1
                out = np.zeros((out_h, out_w, channels), dtype=np.float32)
                for i in range(kh):
                    for j in range(kw):
                        patch = x[i : i + out_h * sh : sh, j : j + out_w * sw : sw, :]
                        out += patch * kernel[i, j, :, 0]

            elif cname == "BatchNormalization":
                gamma, beta, mean, var = self.weights[lname]
                eps = lcfg.get("epsilon", 1e-3)
                out = (x - mean) / np.sqrt(var + eps) * gamma + beta

            elif cname == "ReLU":
                max_val = lcfg.get("max_value", 6.0)
                if max_val is None:
                    out = np.maximum(x, 0.0)
                else:
                    out = np.clip(x, 0.0, max_val)

            elif cname == "Activation":
                act = lcfg.get("activation")
                if act == "hard_silu":
                    out = x * np.clip(x + 3.0, 0.0, 6.0) / 6.0
                elif act == "hard_sigmoid":
                    out = np.clip(x + 3.0, 0.0, 6.0) / 6.0
                elif act == "relu":
                    out = np.maximum(x, 0.0)
                else:
                    raise ValueError(f"Unsupported activation: {act}")

            elif cname == "GlobalAveragePooling2D":
                out = x.mean(axis=(0, 1), keepdims=lcfg.get("keepdims", False))

            elif cname == "Add":
                out = ins[0] + ins[1]

            elif cname == "Multiply":
                out = ins[0] * ins[1]

            else:
                raise ValueError(f"Unsupported layer type: {cname}")

            tensors[lname] = out

        last_layer_name = self.sub_layers[-1]["name"]
        feat_map = tensors[last_layer_name]
        pooled = feat_map.mean(axis=(0, 1))
        # Temperature scaling (T=0.5) calibrates label_smoothing=0.1 logits back to sharp probabilities
        logits = (pooled @ self.dense_kernel + self.dense_bias) / 0.5
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)
        return probs

    def predict(self, image: Image.Image, top_k: int = 3) -> list[dict]:
        """Runs inference on a PIL Image and returns the Top-K flower predictions + verified records."""
        from PIL import ImageOps

        # Phone photos store rotation in EXIF metadata — apply it so the flower is upright
        image = ImageOps.exif_transpose(image)
        crops = self.preprocess_crops(image)
        if self.tf_model is not None:
            batch = np.stack(crops, axis=0)
            raw_probs = self.tf_model.predict(batch, verbose=0)
            # Apply T=0.5 temperature calibration (p^(1/T) normalized) to match _forward_numpy
            calibrated = np.power(np.maximum(raw_probs, 1e-12), 2.0)
            calibrated /= np.sum(calibrated, axis=1, keepdims=True)
            probs = calibrated.mean(axis=0)
        else:
            probs_list = [self._forward_numpy(c) for c in crops]
            probs = np.mean(probs_list, axis=0)

        top_indices = np.argsort(probs)[::-1][:top_k]
        results = []
        for rank, idx in enumerate(top_indices, start=1):
            class_id = int(idx)
            conf = float(probs[class_id])
            flower_data = self.flowers_by_id.get(class_id, {})
            results.append(
                {
                    "rank": rank,
                    "class_id": class_id,
                    "kaggle_id": flower_data.get("kaggle_id", str(class_id + 1)),
                    "confidence": round(conf * 100, 2),
                    "display_name": flower_data.get("display_name", f"Class {class_id}"),
                    "scientific_name": flower_data.get("scientific_name", ""),
                    "flower": flower_data,
                }
            )
        return results


if __name__ == "__main__":
    import time

    engine = FlorinaClassifierEngine()
    print(f"Loaded FlorinaClassifierEngine using: {engine.backend_name}")

    sample_dir = ROOT_DIR / "data" / "sample_images"
    for img_path in sorted(sample_dir.glob("*.jpg")):
        t0 = time.time()
        img = Image.open(img_path)
        preds = engine.predict(img, top_k=3)
        dt = (time.time() - t0) * 1000
        top1 = preds[0]
        print(
            f"{img_path.name:30s} -> #{top1['kaggle_id']} {top1['display_name']} "
            f"({top1['confidence']:.2f}%) [{dt:.0f} ms]"
        )
