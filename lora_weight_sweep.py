"""LoRA loaders that can apply one LoRA at several strengths in a single run.

Both nodes behave like ComfyUI's built-in LoRA loaders when the sweep is off.
When the sweep is on, they return one patched model per weight as a list, and
ComfyUI runs everything downstream once per item, so one click on Run gives one
image per weight with the same seed and prompt.
"""

import logging
import os
import re

import comfy.sd
import comfy.utils
import folder_paths

CATEGORY = "loaders/LoRA Weight Sweep"
MAX_SWEEP_WEIGHTS = 64

_SPLIT_RE = re.compile(r"[,;\s]+")


def parse_sweep_weights(text):
    """Turn '0.25, 0.50 0.75\n1.00' into [0.25, 0.5, 0.75, 1.0]. Empty entries are ignored."""
    weights = []
    bad = []
    for token in _SPLIT_RE.split(str(text or "").strip()):
        if not token:
            continue
        try:
            weights.append(float(token))
        except ValueError:
            bad.append(token)
    if bad:
        raise ValueError(
            "LoRA Weight Sweep: could not read these sweep weights as numbers: "
            + ", ".join(repr(b) for b in bad)
        )
    if not weights:
        raise ValueError(
            "LoRA Weight Sweep: the sweep is enabled but 'sweep_weights' is empty. "
            "Add at least one number, for example: 0.25, 0.50, 0.75, 1.00"
        )
    if len(weights) > MAX_SWEEP_WEIGHTS:
        raise ValueError(
            f"LoRA Weight Sweep: {len(weights)} weights given, the limit is {MAX_SWEEP_WEIGHTS}."
        )
    return weights


def format_weight(value):
    """0.5 -> '0.50', 1 -> '1.00', 0.125 -> '0.125', -0.5 -> '-0.50'."""
    text = f"{float(value):.2f}"
    if abs(float(text) - float(value)) > 1e-9:
        text = f"{float(value):.4f}".rstrip("0")
        if text.endswith("."):
            text += "00"
    if text in ("-0.00", "-0"):
        text = "0.00"
    return text


def make_label(prefix, value):
    prefix = str(prefix or "").strip()
    label = "w" + format_weight(value)
    return f"{prefix}_{label}" if prefix else label


class _LoraCache:
    """Keeps the last loaded LoRA in memory, same idea as the built-in LoraLoader."""

    def __init__(self):
        self.loaded_lora = None

    def get(self, lora_name):
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        if self.loaded_lora is not None and self.loaded_lora[0] == lora_path:
            return self.loaded_lora[1], self.loaded_lora[2]
        lora, metadata = comfy.utils.load_torch_file(lora_path, safe_load=True, return_metadata=True)
        self.loaded_lora = (lora_path, lora, metadata)
        return lora, metadata


def _sweep_inputs():
    return {
        "sweep_enabled": ("BOOLEAN", {
            "default": False,
            "label_on": "Y (Sweep)",
            "label_off": "N (Single)",
            "tooltip": "Off (N): works like a normal LoRA loader and makes one image. "
                       "On (Y): makes one image per weight in 'sweep_weights', all in one run.",
        }),
        "sweep_weights": ("STRING", {
            "default": "0.25, 0.50, 0.75, 1.00",
            "multiline": False,
            "tooltip": "Weights to render when the sweep is on. Separate them with commas, spaces or new lines.",
        }),
        "label_prefix": ("STRING", {
            "default": "lora_sweep",
            "multiline": False,
            "tooltip": "Start of the 'weight_label' output. Connect 'weight_label' to the "
                       "filename_prefix of SaveImage to put the weight in each file name.",
        }),
    }


_STRENGTH = {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}


class _PackNameMeta(type):
    """Keeps this pack's module name on its node classes.

    Some third-party packs import ComfyUI's global NODE_CLASS_MAPPINGS and re-export
    it, so ComfyUI relabels every already loaded custom node with that pack's name.
    This read-only descriptor ignores those later assignments.
    """

    @property
    def RELATIVE_PYTHON_MODULE(cls):
        return "custom_nodes." + os.path.basename(os.path.dirname(os.path.abspath(__file__)))

    @RELATIVE_PYTHON_MODULE.setter
    def RELATIVE_PYTHON_MODULE(cls, value):
        pass


class LoraLoaderModelOnlyWeightSweep(metaclass=_PackNameMeta):
    def __init__(self):
        self._cache = _LoraCache()

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "strength_model": ("FLOAT", dict(_STRENGTH, tooltip="LoRA strength used when the sweep is off (N).")),
        }
        required.update(_sweep_inputs())
        return {"required": required}

    RETURN_TYPES = ("MODEL", "STRING", "FLOAT")
    RETURN_NAMES = ("model", "weight_label", "weight_value")
    OUTPUT_IS_LIST = (True, True, True)
    OUTPUT_TOOLTIPS = (
        "The model with the LoRA applied. One copy per weight when the sweep is on.",
        "Text such as 'lora_sweep_w0.75'. Connect it to filename_prefix on SaveImage.",
        "The LoRA strength that was applied for this image.",
    )
    FUNCTION = "load_lora"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Loads a LoRA onto the diffusion model only. With the sweep off (N) it works like the "
        "built-in LoRA Loader (Model Only). With the sweep on (Y) it applies the LoRA at every "
        "weight in the list and returns them as a list, so one run renders one image per weight."
    )
    SEARCH_ALIASES = ["lora sweep", "lora weight sweep", "lora strength test", "lora model only"]

    def _patch(self, model, lora_name, strength):
        if strength == 0:
            return model
        lora, metadata = self._cache.get(lora_name)
        patched, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0, lora_metadata=metadata)
        return patched

    def load_lora(self, model, lora_name, strength_model, sweep_enabled, sweep_weights, label_prefix):
        if not sweep_enabled:
            weights = [float(strength_model)]
        else:
            weights = parse_sweep_weights(sweep_weights)
            logging.info("[LoRA Weight Sweep] %s at %d weights: %s", lora_name, len(weights),
                         ", ".join(format_weight(w) for w in weights))
        models = [self._patch(model, lora_name, w) for w in weights]
        labels = [make_label(label_prefix, w) for w in weights]
        return (models, labels, [float(w) for w in weights])


class LoraLoaderWeightSweep(metaclass=_PackNameMeta):
    def __init__(self):
        self._cache = _LoraCache()

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "lora_name": (folder_paths.get_filename_list("loras"),),
            "strength_model": ("FLOAT", dict(_STRENGTH, tooltip="LoRA strength on the model when the sweep is off (N).")),
            "strength_clip": ("FLOAT", dict(_STRENGTH, tooltip="LoRA strength on CLIP when the sweep is off (N). "
                                                              "When the sweep is on and 'clip_matches_model' is off, "
                                                              "this fixed value is used for CLIP at every step.")),
            "clip_matches_model": ("BOOLEAN", {
                "default": True,
                "label_on": "Match model",
                "label_off": "Separate",
                "tooltip": "On: during a sweep CLIP gets the same weight as the model. "
                           "Off: CLIP always gets 'strength_clip'.",
            }),
        }
        required.update(_sweep_inputs())
        return {"required": required}

    RETURN_TYPES = ("MODEL", "CLIP", "STRING", "FLOAT")
    RETURN_NAMES = ("model", "clip", "weight_label", "weight_value")
    OUTPUT_IS_LIST = (True, True, True, True)
    OUTPUT_TOOLTIPS = (
        "The model with the LoRA applied.",
        "The CLIP with the LoRA applied.",
        "Text such as 'lora_sweep_w0.75'. Connect it to filename_prefix on SaveImage.",
        "The LoRA strength applied to the model for this image.",
    )
    FUNCTION = "load_lora"
    CATEGORY = CATEGORY
    DESCRIPTION = (
        "Loads a LoRA onto both the diffusion model and CLIP (for SDXL and other models that use "
        "CLIP LoRA weights). With the sweep off (N) it works like the built-in LoRA Loader. With "
        "the sweep on (Y) it returns one model/CLIP pair per weight."
    )
    SEARCH_ALIASES = ["lora sweep", "lora weight sweep", "lora strength test"]

    def _patch(self, model, clip, lora_name, strength_model, strength_clip):
        if strength_model == 0 and strength_clip == 0:
            return model, clip
        lora, metadata = self._cache.get(lora_name)
        return comfy.sd.load_lora_for_models(model, clip, lora, strength_model, strength_clip,
                                             lora_metadata=metadata)

    def load_lora(self, model, clip, lora_name, strength_model, strength_clip, clip_matches_model,
                  sweep_enabled, sweep_weights, label_prefix):
        if not sweep_enabled:
            pairs = [(float(strength_model), float(strength_clip))]
        else:
            weights = parse_sweep_weights(sweep_weights)
            pairs = [(w, w if clip_matches_model else float(strength_clip)) for w in weights]
            logging.info("[LoRA Weight Sweep] %s at %d weights: %s", lora_name, len(weights),
                         ", ".join(format_weight(w) for w in weights))
        models, clips = [], []
        for sm, sc in pairs:
            m, c = self._patch(model, clip, lora_name, sm, sc)
            models.append(m)
            clips.append(c)
        labels = [make_label(label_prefix, sm) for sm, _ in pairs]
        return (models, clips, labels, [sm for sm, _ in pairs])


NODE_CLASS_MAPPINGS = {
    "LoraLoaderModelOnlyWeightSweep": LoraLoaderModelOnlyWeightSweep,
    "LoraLoaderWeightSweep": LoraLoaderWeightSweep,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoraLoaderModelOnlyWeightSweep": "LoRA Loader Model Only (Weight Sweep)",
    "LoraLoaderWeightSweep": "LoRA Loader (Weight Sweep)",
}
