import node_helpers
import comfy.utils
import torch
from comfy.comfy_types import IO

class CLIPTextEncodeFlux:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "clip": ("CLIP", ),
            "clip_l": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "t5xxl": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1}),
            }}
    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"

    CATEGORY = "advanced/conditioning/flux"

    def encode(self, clip, clip_l, t5xxl, guidance):
        tokens = clip.tokenize(clip_l)
        tokens["t5xxl"] = clip.tokenize(t5xxl)["t5xxl"]

        return (clip.encode_from_tokens_scheduled(tokens, add_dict={"guidance": guidance}), )

class FluxGuidance:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "conditioning": ("CONDITIONING", ),
            "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 100.0, "step": 0.1}),
            }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "append"

    CATEGORY = "advanced/conditioning/flux"

    def append(self, conditioning, guidance):
        c = node_helpers.conditioning_set_values(conditioning, {"guidance": guidance})
        return (c, )


class FluxDisableGuidance:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "conditioning": ("CONDITIONING", ),
            }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "append"

    CATEGORY = "advanced/conditioning/flux"
    DESCRIPTION = "This node completely disables the guidance embed on Flux and Flux like models"

    def append(self, conditioning):
        c = node_helpers.conditioning_set_values(conditioning, {"guidance": None})
        return (c, )


PREFERED_KONTEXT_RESOLUTIONS = [
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
]


class FluxKontextImageScale:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"image": ("IMAGE", ),
                            },
               }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "scale"

    CATEGORY = "advanced/conditioning/flux"
    DESCRIPTION = "This node resizes the image to one that is more optimal for flux kontext."

    def scale(self, image):
        width = image.shape[2]
        height = image.shape[1]
        aspect_ratio = width / height
        _, width, height = min((abs(aspect_ratio - w / h), w, h) for w, h in PREFERED_KONTEXT_RESOLUTIONS)
        image = comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "center").movedim(1, -1)
        return (image, )


class FluxKontextMultiReferenceLatentMethod:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "conditioning": ("CONDITIONING", ),
            "reference_latents_method": (("offset", "index"), ),
            }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "append"
    EXPERIMENTAL = True

    CATEGORY = "advanced/conditioning/flux"

    def append(self, conditioning, reference_latents_method):
        c = node_helpers.conditioning_set_values(conditioning, {"reference_latents_method": reference_latents_method})
        return (c, )


class FluxKontextSplitSizes:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scaled_image": ("IMAGE",),    # output of FluxKontextImageScale
                "left_image": ("IMAGE",),      # originals used in ImageStitch (image1)
                "right_image": ("IMAGE",),     # originals used in ImageStitch (image2)
                "match_image_size": ("BOOLEAN", {"default": True}),
                "spacing_width": ("INT", {"default": 0, "min": 0, "max": 1024, "step": 1}),
            }
        }

    RETURN_TYPES = (IO.INT, IO.INT, IO.INT, IO.INT, IO.INT)
    RETURN_NAMES = ("seam_x", "left_width", "right_width", "total_width", "height")
    FUNCTION = "split_sizes"
    CATEGORY = "advanced/conditioning/flux"

    def split_sizes(self, scaled_image: torch.Tensor, left_image: torch.Tensor, right_image: torch.Tensor,
                    match_image_size: bool, spacing_width: int):
        # Final (after FluxKontextImageScale)
        _, Ht, Wt, _ = scaled_image.shape

        # Pre-stitch originals
        _, h1, w1, _ = left_image.shape
        _, h2, w2, _ = right_image.shape

        # ImageStitch forces even spacing when > 0
        s_even = spacing_width + (spacing_width % 2) if spacing_width > 0 else 0

        if match_image_size:
            # Right resized to match left height for horizontal stitch
            w2_resized = int(round(h1 * (w2 / max(1, h2))))
            H0 = h1
            W0 = w1 + s_even + w2_resized
            x0 = w1 + s_even
        else:
            # Heights padded to max; widths unchanged
            H0 = max(h1, h2)
            W0 = w1 + s_even + w2
            x0 = w1 + s_even

        # FluxKontextImageScale: resize-to-fill + center crop
        s = max(Wt / max(1, W0), Ht / max(1, H0))
        x_off = max(0.0, (W0 * s - Wt) / 2.0)

        seam_x = int(round(x0 * s - x_off))
        seam_x = max(0, min(Wt, seam_x))

        left_width = seam_x
        right_width = Wt - seam_x
        total_width = Wt
        height = Ht

        return seam_x, left_width, right_width, total_width, height

NODE_CLASS_MAPPINGS = {
    "CLIPTextEncodeFlux": CLIPTextEncodeFlux,
    "FluxGuidance": FluxGuidance,
    "FluxDisableGuidance": FluxDisableGuidance,
    "FluxKontextImageScale": FluxKontextImageScale,
    "FluxKontextMultiReferenceLatentMethod": FluxKontextMultiReferenceLatentMethod,
}

NODE_CLASS_MAPPINGS.update({
    "FluxKontextSplitSizes": FluxKontextSplitSizes,
})
