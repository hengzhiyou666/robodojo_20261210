"""Local, independent CUDA backends for tool selection and text-guided masks."""

import json
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from PIL import Image


_WEIGHTS = Path(__file__).resolve().parents[2] / "1_models"
_SYSTEM = (
    "You control a robot through tools. Every decision is yours. Use the current state "
    "and observations to make physical progress toward the goal. 2D detections need "
    "measurement for 3D targeting. Grasp poses and checked plans do not move the robot. "
    "Only move executes a plan. Closing the fingers at a grasp pose attempts a grip. "
    "Transport requires a closed hand. A finger command alone never moves an arm. "
    "Do not equate wrist movement with object movement. Respect the requested output format."
)


class VisionModels:
    """Load each model only when first used. No conversation or tracking state is kept."""

    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError("VisionModels requires CUDA")
        self.device = torch.device("cuda")

    @cached_property
    def _qwen(self):
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

        path = _WEIGHTS / "Qwen3.5-4B"
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        ).to(self.device).eval()
        return processor, model

    @cached_property
    def _sam(self):
        from transformers import Sam3Model, Sam3Processor

        # Sam3Model extracts the image detector from the local video checkpoint.
        path = _WEIGHTS / "sam3"
        processor = Sam3Processor.from_pretrained(path, local_files_only=True)
        model = Sam3Model.from_pretrained(
            path, dtype=torch.float32, local_files_only=True
        ).to(self.device).eval()
        return processor, model

    @torch.inference_mode()
    def _reply(self, text, image=None, *, allowed=None, tokens=32):
        processor, model = self._qwen
        content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": text}]
        prompt = processor.apply_chat_template(
            [{"role":"system", "content": _SYSTEM}, {"role":"user","content":content}],
            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        images = [Image.fromarray(image)] if image is not None else None
        inputs = processor(text=prompt, images=images, return_tensors="pt").to(self.device)
        if allowed is not None:
            # Every category is a single tokenizer item. Select from its actual
            # next-token logits, not a free-text response mapped to a default.
            codes = [processor.tokenizer.encode(k, add_special_tokens=False) for k in allowed]
            if any(len(c) != 1 for c in codes) or len({tuple(c) for c in codes}) != len(codes):
                raise ValueError("Action codes must be distinct single tokens")
            scores = model(**inputs, logits_to_keep=1, use_cache=False).logits[0,-1]
            subset = scores[[c[0] for c in codes]].float()
            if not torch.isfinite(subset).all():
                raise ValueError("Invalid model logits")
            return allowed[int(subset.argmax())]
        output = model.generate(**inputs, do_sample=False, max_new_tokens=tokens,
                                pad_token_id=processor.tokenizer.pad_token_id)
        return processor.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def select(self, instruction, menu, context, image):
        from .choices import bind, recent
        state = dict(context[-1])
        state.pop("request", None)
        info = json.dumps(dict(recent=recent(context[:-1]), actual_state=state),
                          separators=(",",":"),ensure_ascii=False)
        choices = "\n".join(f"{k} - {v['description']}" for k,v in menu.items())
        base = f"Goal: {instruction}\n{info}\n"
        key = self._reply(base + "Choose ONE next tool for actual physical progress. Available commands:\n"
                          + choices + "\nOutput only the lowercase command word.", image, allowed=list(menu))
        variants = menu[key]["bindings"]
        index = 0
        if len(variants) > 1:
            labels = [str(n) for n in range(10)] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            # Select a group first if a detector found many instances.
            indices = list(range(len(variants)))
            while len(indices) > 1:
                size = (len(indices)+len(labels)-1)//len(labels)
                groups = [indices[j:j+size] for j in range(0,len(indices),size)]
                prompts = [f"{labels[n]} - "+json.dumps([variants[j] for j in group])
                           for n,group in enumerate(groups)]
                answer = self._reply(base + f"Selected {key}. Choose parameters for this tool. "
                       "auto compares both available arms. Choose the best option by its single index.\n"
                       + "\n".join(prompts) + "\nOutput only the index.", image, allowed=labels[:len(groups)])
                indices = groups[labels.index(answer)]
            index = indices[0]
        extra = None
        if key == "find":
            extra = self._reply(f"Goal: {instruction}\nExtract only the short English visual noun phrase "
                 "for the object to locate. Include specified color if any. No verbs or explanation.",
                 image, tokens=24).strip('" .')
        if key in ("carry","free"):
            extra = self._reply(base + f'Plan relative {key} displacement for {variants[index]["arm"]}. '
                    'World +Z is upward. Output ONLY the JSON array [dx,dy,dz] in centimeters, '
                    'with three numeric values. No text or Markdown.', tokens=25)
        if key == "finish":
            extra = self._reply(base+"Summarize evidence or uncertainty in one brief sentence.",tokens=48)
        return json.dumps(bind(menu,key,index,extra),ensure_ascii=False),dict(
            allowed=list(menu), selected=key, bindings=variants, index=index, argument=extra)

    @torch.inference_mode()
    def segment(self, rgb: np.ndarray, prompt: str) -> list[dict]:
        """Return independent full-resolution boolean masks in descending score order."""
        processor, model = self._sam
        inputs = processor(images=Image.fromarray(rgb), text=prompt, return_tensors="pt").to(self.device)
        result = processor.post_process_instance_segmentation(
            model(**inputs), threshold=0.3, mask_threshold=0.5, target_sizes=[rgb.shape[:2]]
        )[0]
        masks = result["masks"].bool().cpu().numpy()
        scores = result["scores"].tolist()
        return [
            {"mask": masks[i], "score": scores[i]}
            for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            if masks[i].any()
        ]
