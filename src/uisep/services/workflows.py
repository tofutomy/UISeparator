from __future__ import annotations

import json
import secrets
from typing import Any

Workflow = dict[str, dict[str, Any]]


def _prefix(operation: str) -> str:
    return f"uisep/{operation}-{secrets.token_hex(4)}"


def sam31_workflow(
    image_name: str,
    checkpoint: str,
    bboxes: list[dict[str, int]],
    *,
    threshold: float = 0.5,
    refine_iterations: int = 2,
    positive_coords: list[dict[str, int]] | None = None,
    negative_coords: list[dict[str, int]] | None = None,
) -> Workflow:
    """Build an API workflow with real ComfyUI links for every SAM prompt.

    ``SAM3_Detect`` marks boxes and point strings as ``forceInput`` sockets.
    Passing Python lists/strings directly therefore fails prompt validation.
    Each box gets its own SAM node so output images stay in proposal order.
    """

    workflow: Workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
    }
    boxes: list[dict[str, int] | None] = list(bboxes)
    if not boxes:
        # Point-only correction remains useful when the user has not drawn a
        # replacement box. SAM receives no box socket in this case.
        boxes = [None]

    next_id = 3
    for index, box in enumerate(boxes):
        sam_inputs: dict[str, Any] = {
            "model": ["2", 0],
            "image": ["1", 0],
            "threshold": threshold,
            "refine_iterations": refine_iterations,
            "individual_masks": False,
        }
        if box is not None:
            box_id = str(next_id)
            next_id += 1
            workflow[box_id] = {
                "class_type": "PrimitiveBoundingBox",
                "inputs": {
                    "x": int(box["x"]),
                    "y": int(box["y"]),
                    "width": max(1, int(box["width"])),
                    "height": max(1, int(box["height"])),
                },
            }
            sam_inputs["bboxes"] = [box_id, 0]

        for input_name, coordinates in (
            ("positive_coords", positive_coords),
            ("negative_coords", negative_coords),
        ):
            if not coordinates:
                continue
            string_id = str(next_id)
            next_id += 1
            workflow[string_id] = {
                "class_type": "PrimitiveString",
                "inputs": {"value": json.dumps(coordinates, ensure_ascii=False)},
            }
            sam_inputs[input_name] = [string_id, 0]

        sam_id = str(next_id)
        mask_image_id = str(next_id + 1)
        save_id = str(next_id + 2)
        next_id += 3
        workflow[sam_id] = {"class_type": "SAM3_Detect", "inputs": sam_inputs}
        workflow[mask_image_id] = {
            "class_type": "MaskToImage",
            "inputs": {"mask": [sam_id, 0]},
        }
        workflow[save_id] = {
            "class_type": "SaveImage",
            "inputs": {
                "images": [mask_image_id, 0],
                "filename_prefix": _prefix(f"sam-{index:03d}"),
            },
        }
    return workflow


def birefnet_workflow(image_name: str, model_name: str) -> Workflow:
    """ComfyUI native background-removal workflow used as an alpha prior."""

    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": model_name}},
        "3": {
            "class_type": "RemoveBackground",
            "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0]},
        },
        "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
        "5": {
            "class_type": "SaveImage",
            "inputs": {"images": ["4", 0], "filename_prefix": _prefix("birefnet")},
        },
    }


def qwen_layered_workflow(
    image_name: str,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    *,
    prompt: str = "",
    steps: int = 50,
    cfg: float = 4.0,
    layers: int = 8,
    seed: int = 0,
) -> Workflow:
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        # The official fp8mixed file contains Comfy quantization metadata and
        # keeps sensitive layers at higher precision. "default" preserves that
        # embedded mixed-precision layout instead of quantizing it a second time.
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": prompt}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": " "}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["4", 0]}},
        "8": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["7", 0]}},
        "9": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["7", 0]}},
        "10": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 1.0}},
        "11": {"class_type": "GetImageSize", "inputs": {"image": ["1", 0]}},
        "12": {
            "class_type": "EmptyQwenImageLayeredLatentImage",
            "inputs": {"width": ["11", 0], "height": ["11", 1], "layers": layers, "batch_size": 1},
        },
        "13": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["10", 0],
                "positive": ["8", 0],
                "negative": ["9", 0],
                "latent_image": ["12", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "14": {
            "class_type": "LatentCutToBatch",
            "inputs": {"samples": ["13", 0], "dim": "t", "slice_size": 1},
        },
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["4", 0]}},
        "16": {
            "class_type": "SaveImage",
            "inputs": {"images": ["15", 0], "filename_prefix": _prefix("layers")},
        },
    }


def qwen_inpaint_workflow(
    image_name: str,
    mask_name: str,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    controlnet_name: str,
    *,
    prompt: str,
    seed: int = 0,
    steps: int = 20,
    cfg: float = 2.5,
    expand: int = 8,
    blur_radius: int = 4,
) -> Workflow:
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {"class_type": "LoadImage", "inputs": {"image": mask_name}},
        "3": {"class_type": "ImageToMask", "inputs": {"image": ["2", 0], "channel": "red"}},
        "4": {
            "class_type": "GrowMask",
            "inputs": {"mask": ["3", 0], "expand": expand, "tapered_corners": True},
        },
        "5": {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}},
        "6": {
            "class_type": "ImageBlur",
            "inputs": {"image": ["5", 0], "blur_radius": blur_radius, "sigma": 1.0},
        },
        "7": {"class_type": "ImageToMask", "inputs": {"image": ["6", 0], "channel": "red"}},
        "8": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "9": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "10": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "11": {"class_type": "ControlNetLoader", "inputs": {"control_net_name": controlnet_name}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9", 0], "text": prompt}},
        "13": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9", 0], "text": " "}},
        "14": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["1", 0]}},
        "15": {"class_type": "VAEEncode", "inputs": {"pixels": ["14", 0], "vae": ["10", 0]}},
        "16": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["15", 0], "mask": ["7", 0]}},
        "17": {
            "class_type": "ControlNetInpaintingAliMamaApply",
            "inputs": {
                "positive": ["12", 0],
                "negative": ["13", 0],
                "control_net": ["11", 0],
                "vae": ["10", 0],
                "image": ["14", 0],
                "mask": ["7", 0],
                "strength": 1.0,
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        },
        "18": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["8", 0], "shift": 3.1}},
        "19": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["18", 0],
                "positive": ["17", 0],
                "negative": ["17", 1],
                "latent_image": ["16", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "20": {"class_type": "VAEDecode", "inputs": {"samples": ["19", 0], "vae": ["10", 0]}},
        "21": {
            "class_type": "SaveImage",
            "inputs": {"images": ["20", 0], "filename_prefix": _prefix("inpaint")},
        },
    }


def qwen_edit_workflow(
    image_name: str,
    unet_name: str,
    clip_name: str,
    vae_name: str,
    *,
    prompt: str,
    seed: int = 0,
    steps: int = 40,
    cfg: float = 4.0,
    reference_names: list[str] | None = None,
) -> Workflow:
    """Qwen-Image-Edit-2511 API workflow using ComfyUI's native nodes.

    Up to two extra references are accepted.  The node supports optional image
    inputs, so absent references are intentionally omitted from its input map.
    """

    references = [image_name, *(reference_names or [])][:3]
    workflow: Workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": references[0]}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": clip_name, "type": "qwen_image", "device": "default"},
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "5": {"class_type": "FluxKontextImageScale", "inputs": {"image": ["1", 0]}},
        "6": {"class_type": "VAEEncode", "inputs": {"pixels": ["5", 0], "vae": ["4", 0]}},
        "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["2", 0], "shift": 3.1}},
        "8": {"class_type": "CFGNorm", "inputs": {"model": ["7", 0], "strength": 1.0}},
    }
    image_inputs: dict[str, Any] = {"image1": ["5", 0]}
    for offset, reference in enumerate(references[1:], start=2):
        load_id = str(20 + offset)
        scale_id = str(30 + offset)
        workflow[load_id] = {"class_type": "LoadImage", "inputs": {"image": reference}}
        workflow[scale_id] = {"class_type": "FluxKontextImageScale", "inputs": {"image": [load_id, 0]}}
        image_inputs[f"image{offset}"] = [scale_id, 0]
    workflow.update(
        {
            "9": {
                "class_type": "TextEncodeQwenImageEditPlus",
                "inputs": {"clip": ["3", 0], "prompt": " ", **image_inputs},
            },
            "10": {
                "class_type": "TextEncodeQwenImageEditPlus",
                "inputs": {"clip": ["3", 0], "prompt": prompt, **image_inputs},
            },
            "11": {
                "class_type": "FluxKontextMultiReferenceLatentMethod",
                "inputs": {
                    "conditioning": ["10", 0],
                    "latent": ["6", 0],
                    "reference_latents_method": "index_timestep_zero",
                },
            },
            "12": {
                "class_type": "FluxKontextMultiReferenceLatentMethod",
                "inputs": {
                    "conditioning": ["9", 0],
                    "latent": ["6", 0],
                    "reference_latents_method": "index_timestep_zero",
                },
            },
            "13": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["8", 0],
                    "positive": ["11", 0],
                    "negative": ["12", 0],
                    "latent_image": ["6", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["4", 0]}},
            "15": {
                "class_type": "SaveImage",
                "inputs": {"images": ["14", 0], "filename_prefix": _prefix("edit")},
            },
        }
    )
    return workflow


def required_node_types(workflow: Workflow) -> set[str]:
    return {str(node["class_type"]) for node in workflow.values()}
