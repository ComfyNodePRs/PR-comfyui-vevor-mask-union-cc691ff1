"""VLM-guided outpaint plate strategy (Listing): JSON → letterbox / resize+pad + Qwen prompt."""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
from PIL import Image

from listing_brand_rules import LISTING_OUTPAINT_PROMPT_SUFFIX, LISTING_RULES_MARKER


def _load_letterbox():
    from text_render import _feather_margin_mask, letterbox_to_target

    return letterbox_to_target, _feather_margin_mask


SCHEMA_KEY = "vevor/outpaint-plate-strategy/1"

OUTPAINT_VLM_STRATEGY_PROMPT_SKELETON = """You are a listing ad layout analyst. Inspect the reference image and propose how to place it on a target canvas for margin-only AI outpainting (product/text must not move).

Target canvas: {{target_w}}×{{target_h}} pixels.

Respond with ONLY one JSON object (no markdown), schema "{{schema}}":
{
  "schema": "{{schema}}",
  "target_plate": { "width": {{target_w}}, "height": {{target_h}} },
  "layout": {
    "valign": "bottom|top|center",
    "halign": "center|left|right",
    "fill_mode": "edge_extend|reflect|solid",
    "fill_color": "#ffffff"
  },
  "structure": {
    "subject_anchor": "where product/footer sits",
    "footer_flush_bottom": true,
    "dominant_background": "sky|studio|floor|mixed",
    "margin_risk": ["short English tags"]
  },
  "outpaint_guidance": {
    "margin_prompt_en": "2-5 sentences: what to extend in each margin band, spatial continuity cues",
    "avoid": ["short English tags for Qwen negative additions"]
  },
  "community_chain": {
    "prefer": "letterbox_vevor|resize_and_pad",
    "reason": "one short English sentence"
  }
}

Rules:
- Default valign bottom when footer text or product sits on lower third (typical Amazon listing ad).
- prefer resize_and_pad ONLY for evenly centered product on empty studio with no footer anchor; else letterbox_vevor.
- margin_prompt_en must reinforce: extend background only, no new text, align trees/rooflines at x-positions.""".strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        raise ValueError("empty VLM response")
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, re.I)
    if fence:
        raw = fence.group(1).strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("VLM response has no JSON object")
    data = json.loads(raw[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("strategy JSON must be an object")
    return data


def _normalize_strategy(data: dict[str, Any], target_w: int, target_h: int) -> dict[str, Any]:
    layout = data.get("layout") if isinstance(data.get("layout"), dict) else {}
    valign = str(layout.get("valign", "bottom")).lower()
    halign = str(layout.get("halign", "center")).lower()
    fill_mode = str(layout.get("fill_mode", "edge_extend")).lower()
    if valign not in ("top", "bottom", "center"):
        valign = "bottom"
    if halign not in ("left", "right", "center"):
        halign = "center"
    if fill_mode not in ("reflect", "edge_extend", "solid"):
        fill_mode = "edge_extend"
    fill_color = str(layout.get("fill_color", "#ffffff"))

    chain = "letterbox_vevor"
    cc = data.get("community_chain") if isinstance(data.get("community_chain"), dict) else {}
    prefer = str(cc.get("prefer", "")).lower()
    if prefer == "resize_and_pad" and valign == "center" and halign == "center":
        chain = "resize_and_pad"

    guidance = data.get("outpaint_guidance") if isinstance(data.get("outpaint_guidance"), dict) else {}
    margin_prompt = str(guidance.get("margin_prompt_en", "")).strip()
    avoid = guidance.get("avoid")
    avoid_list = [str(x).strip() for x in avoid] if isinstance(avoid, list) else []

    normalized = {
        "schema": SCHEMA_KEY,
        "target_plate": {"width": int(target_w), "height": int(target_h)},
        "layout": {
            "valign": valign,
            "halign": halign,
            "fill_mode": fill_mode,
            "fill_color": fill_color,
        },
        "structure": data.get("structure") if isinstance(data.get("structure"), dict) else {},
        "outpaint_guidance": {"margin_prompt_en": margin_prompt, "avoid": avoid_list},
        "community_chain": {"prefer": chain, "reason": str(cc.get("reason", ""))},
    }
    return normalized


def _resize_and_pad_center(array: np.ndarray, target_w: int, target_h: int, padding_color="white"):
    """Semantics aligned with Comfy ``ResizeAndPadImage`` (center pad, white/black)."""
    src = Image.fromarray(array).convert("RGB")
    scale = min(target_w / src.width, target_h / src.height)
    new_w = max(1, int(round(src.width * scale)))
    new_h = max(1, int(round(src.height * scale)))
    scaled = src.resize((new_w, new_h), Image.LANCZOS)
    if padding_color == "black":
        fill = (0, 0, 0)
    else:
        fill = (255, 255, 255)
    canvas = Image.new("RGB", (target_w, target_h), fill)
    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    canvas.paste(scaled, (left, top))
    margin_mask = np.ones((target_h, target_w), dtype=np.float32)
    margin_mask[top : top + new_h, left : left + new_w] = 0.0
    rgb = np.asarray(canvas).astype(np.float32) / 255.0
    return rgb, margin_mask


class VevorOutpaintStrategyParse:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vlm_response": ("STRING", {"forceInput": True, "multiline": True}),
                "target_w": ("INT", {"default": 2048, "min": 64, "max": 8192, "step": 8}),
                "target_h": ("INT", {"default": 2048, "min": 64, "max": 8192, "step": 8}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = (
        "strategy_json",
        "valign",
        "halign",
        "fill_mode",
        "chain_mode",
        "margin_prompt_addon",
    )
    FUNCTION = "parse"
    CATEGORY = "vevor/outpaint"

    def parse(self, vlm_response: str, target_w: int, target_h: int):
        data = _extract_json_object(vlm_response)
        norm = _normalize_strategy(data, target_w, target_h)
        margin = str(norm["outpaint_guidance"].get("margin_prompt_en", ""))
        return (
            json.dumps(norm, ensure_ascii=False, indent=2),
            norm["layout"]["valign"],
            norm["layout"]["halign"],
            norm["layout"]["fill_mode"],
            norm["community_chain"]["prefer"],
            margin,
        )


class VevorOutpaintPromptFromStrategy:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_prompt": (
                    "STRING",
                    {"multiline": True, "dynamicPrompts": False, "default": ""},
                ),
            },
            "optional": {
                "strategy_json": ("STRING", {"forceInput": True, "multiline": True}),
                "margin_prompt_addon": ("STRING", {"forceInput": True, "multiline": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("outpaint_prompt",)
    FUNCTION = "merge"
    CATEGORY = "vevor/outpaint"

    def merge(self, base_prompt: str, strategy_json: str = "", margin_prompt_addon: str = ""):
        base = str(base_prompt or "").strip()
        extra = str(margin_prompt_addon or "").strip()
        if not extra and strategy_json:
            try:
                data = json.loads(strategy_json)
                extra = str(
                    (data.get("outpaint_guidance") or {}).get("margin_prompt_en", "")
                ).strip()
            except (json.JSONDecodeError, TypeError):
                pass
        struct = ""
        if strategy_json:
            try:
                data = json.loads(strategy_json)
                struct = json.dumps(data.get("structure") or {}, ensure_ascii=False)
            except (json.JSONDecodeError, TypeError):
                struct = ""
        parts = [base]
        if extra:
            parts.append("\n\n[VLM margin guidance]\n" + extra)
        if struct and struct != "{}":
            parts.append("\n\n[VLM structure JSON]\n" + struct)
        if LISTING_RULES_MARKER not in base:
            parts.append(LISTING_OUTPAINT_PROMPT_SUFFIX)
        return ("\n".join(parts).strip(),)


class VevorOutpaintPlateFromStrategy:
    """Plate + margin mask: ``resize_and_pad`` (ResizeAndPadImage-style) or letterbox_vevor."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_w": ("INT", {"default": 2048, "min": 64, "max": 8192, "step": 8}),
                "target_h": ("INT", {"default": 2048, "min": 64, "max": 8192, "step": 8}),
            },
            "optional": {
                "strategy_json": ("STRING", {"forceInput": True, "multiline": True}),
                "valign": ("STRING", {"default": "bottom"}),
                "halign": ("STRING", {"default": "center"}),
                "fill_mode": ("STRING", {"default": "edge_extend"}),
                "fill_color": ("STRING", {"default": "#ffffff"}),
                "chain_mode": (
                    "STRING",
                    {"default": "letterbox_vevor"},
                ),
                "feather": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
                "padding_color": (["white", "black"], {"default": "white"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "margin_mask", "chain_used")
    FUNCTION = "plate"
    CATEGORY = "vevor/outpaint"

    def plate(
        self,
        image,
        target_w,
        target_h,
        strategy_json="",
        valign="bottom",
        halign="center",
        fill_mode="edge_extend",
        fill_color="#ffffff",
        chain_mode="letterbox_vevor",
        feather=0,
        padding_color="white",
    ):
        if strategy_json:
            try:
                norm = _normalize_strategy(_extract_json_object(strategy_json), target_w, target_h)
                layout = norm["layout"]
                valign = layout["valign"]
                halign = layout["halign"]
                fill_mode = layout["fill_mode"]
                fill_color = layout["fill_color"]
                chain_mode = norm["community_chain"]["prefer"]
            except (ValueError, json.JSONDecodeError):
                pass

        import torch

        letterbox_to_target, feather_margin = _load_letterbox()
        frames = []
        masks = []
        chain_used = str(chain_mode)
        for frame in image:
            array = np.clip(255.0 * frame.cpu().numpy(), 0, 255).astype(np.uint8)
            if chain_used == "resize_and_pad":
                rgb, margin = _resize_and_pad_center(
                    array, int(target_w), int(target_h), padding_color
                )
                if feather > 0:
                    margin = feather_margin(margin, int(feather))
            else:
                rgb, margin = letterbox_to_target(
                    array,
                    int(target_w),
                    int(target_h),
                    fill_mode,
                    fill_color,
                    valign=str(valign).lower(),
                    halign=str(halign).lower(),
                    feather=int(feather),
                )
            frames.append(rgb)
            masks.append(margin)
        return (
            torch.from_numpy(np.stack(frames).astype(np.float32)),
            torch.from_numpy(np.stack(masks).astype(np.float32)),
            chain_used,
        )


NODE_CLASS_MAPPINGS = {
    "VevorOutpaintStrategyParse": VevorOutpaintStrategyParse,
    "VevorOutpaintPromptFromStrategy": VevorOutpaintPromptFromStrategy,
    "VevorOutpaintPlateFromStrategy": VevorOutpaintPlateFromStrategy,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VevorOutpaintStrategyParse": "Outpaint · parse strategy JSON",
    "VevorOutpaintPromptFromStrategy": "Outpaint · merge Qwen prompt",
    "VevorOutpaintPlateFromStrategy": "Outpaint · plate from strategy (community)",
}