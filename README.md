# ComfyUI LoRA Weight Sweep

Two LoRA loader nodes that can render a LoRA at several strengths in one run.

Normally, testing a LoRA at 0.25, 0.50, 0.75 and 1.00 means changing the strength and pressing Run four times, or setting up an XY plot with extra node packs. These nodes do it with one switch:

- **Sweep off (N), the default:** the node behaves like the built-in LoRA loader and makes one image.
- **Sweep on (Y):** the node applies the LoRA once per weight in the `sweep_weights` list and passes each version downstream. ComfyUI then samples, decodes and saves once per weight, so one click on Run gives the whole strip with the same seed and prompt.

No extra dependencies and no other custom nodes are needed.

## Nodes

| Node | Replaces | Use it for |
| --- | --- | --- |
| **LoRA Loader Model Only (Weight Sweep)** | LoRA Loader (Model Only) | Flux, Flux 2 / Klein, Krea 2, Qwen-Image, Z-Image, Anima, MOSS-Image, Ideogram 4, Wan and other model-only workflows |
| **LoRA Loader (Weight Sweep)** | LoRA Loader | SDXL / SD 1.5 workflows that also load the LoRA into CLIP |

Both are in the node menu under `loaders > LoRA Weight Sweep`.

### Inputs

- `model` (and `clip` on the Model + CLIP node): same as the built-in loaders.
- `lora_name`: the LoRA to test.
- `strength_model` (and `strength_clip`): the strength used when the sweep is **off**.
- `sweep_enabled`: **N (Single)** by default. Set it to **Y (Sweep)** to render the list.
- `sweep_weights`: the weights to render, separated by commas, spaces or new lines. Default `0.25, 0.50, 0.75, 1.00`. `0.00` is allowed and gives the plain model without the LoRA, which is handy as the first panel of a comparison.
- `label_prefix`: the start of the label output. Default `lora_sweep`.
- `clip_matches_model` (Model + CLIP node only): on by default, so during a sweep CLIP gets the same weight as the model. Turn it off to keep CLIP at the fixed `strength_clip` value.

### Outputs

- `model` (and `clip`)
- `weight_label`: text like `lora_sweep_w0.75`
- `weight_value`: the strength as a number

If you connect `weight_label` to `filename_prefix` on **Save Image**, every saved file carries its weight, for example `lora_sweep_w0.75_00001_.png`.

## How to use it

1. In your workflow, delete the LoRA loader (or bypass it) and add **LoRA Loader Model Only (Weight Sweep)** in its place. Wire `model` through it to your sampler or guider.
2. Pick the LoRA.
3. Leave `sweep_enabled` at **N** for normal use.
4. To compare strengths, set `sweep_enabled` to **Y**, type the weights, set the sampler seed to **fixed**, and press Run once.
5. Optional: convert the `filename_prefix` input of Save Image to an input and connect `weight_label` to it.

The LoRA file is read from disk once and reused for every weight, the same way the built-in loader caches it.

## Example workflows

Both examples use **LoRA Loader Model Only (Weight Sweep)** with `sweep_enabled` set to **Y**, weights `0.00, 0.25, 0.50, 0.75, 1.00`, a fixed seed, and `weight_label` connected to `filename_prefix` on Save Image, so each file name shows its weight. Change the model, LoRA and prompt to fit your own setup.

### Krea 2 Turbo + darkbrush

`example_workflows/lora_weight_sweep_krea2_turbo_darkbrush.json` runs Krea 2 Turbo with Krea's official darkbrush style LoRA (trigger: `monochrome ink wash style`) on a lighthouse on a rocky coast at dusk.

![Krea 2 Turbo darkbrush sweep from 0.00 to 1.00](demo/demo_weight_sweep_strip.jpg)

### Anima + Arthur Rackham pen and ink watercolor

`example_workflows/lora_weight_sweep_anima_rackham.json` runs Anima base v1.0 (Qwen3 0.6B text encoder, Qwen-Image VAE) with an Arthur Rackham pen and ink watercolor style LoRA on an old bearded storybook goblin-wizard with a lantern under a gnarled oak tree, at 896x1152. The prompt describes only the scene, with no style words and no trigger tag, so 0.00 is plain Anima and 1.00 shows the full LoRA. Settings: 30 steps, CFG 4.5, er_sde, simple.

![Anima Arthur Rackham sweep from 0.00 to 1.00](demo/demo_weight_sweep_anima_strip.jpg)

The Anima + Arthur Rackham example workflow in ComfyUI:

![Anima Arthur Rackham example workflow with the LoRA Loader Model Only (Weight Sweep) node](demo/demo_workflow_anima_rackham.png)

## Notes

- Every weight is a full sampling pass, so a sweep of 5 weights takes about 5 times as long as one image.
- Very long lists are refused (limit: 64 weights) so a typo cannot queue hundreds of renders.
- A strength of 0 skips loading the LoRA and passes the model through unchanged.

## Install

Clone into `ComfyUI/custom_nodes` and restart ComfyUI:

```
cd ComfyUI/custom_nodes
git clone https://github.com/studio-ai-atelier/comfyui-lora-weight-sweep.git
```

## License

MIT. Made by Studio AI Atelier.
