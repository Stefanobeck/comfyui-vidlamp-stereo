# Vidlamp Stereo

> Part of **[Vidlamp](https://github.com/Stefanobeck/vidlamp)**, the free app that turns ComfyUI into a simple studio for images, videos, music and voices. These nodes work in any ComfyUI, with or without Vidlamp.

Stereoscopic 3D for ComfyUI from any video (or image) and its depth map. Pure torch, no extra dependencies.

## Nodes

**Vidlamp Stereo 3D** — `images` + `depth` (bright = near) → stereo frames.
- `output_format`: side by side, side by side half, over/under, cross-eyed, red/cyan anaglyph (Dubois), red/blue
  anaglyph (half colour), left only, right only.
- `divergence` (% of the width, capped at 6), `convergence` (depth on the screen plane), `balance`, `depth_gamma`,
  `edge_expand`, `smooth`, `normalize` (one depth range for the whole clip by default), `swap_eyes`.
- Occlusions with a z-buffer (the nearer pixel wins), uncovered areas filled from the background side.

**Vidlamp Depth Detail Merge** — `base_depth` (steady, e.g. Video Depth Anything) + `detail_depth` (sharp,
e.g. MoGe-2) → the large shapes of the first with the fine relief of the second, without its frame-to-frame flicker.

**360 (equirectangular)** — `panorama_360` on Vidlamp Stereo 3D: the shift wraps around the left/right
borders, fades towards the poles and is zero at infinity (use `side_by_side` or `over_under_full`, the full-height
over/under). **Vidlamp Project to 360** puts ordinary frames (a pose, depth or edges video) at the centre of a
black equirectangular canvas with a given horizontal field of view: the guide of a 360 video. **Vidlamp Roll 360**
turns a 360 video by half a turn (the seam goes to the middle to be repainted; the same node turns it back).

## Typical graph

Load Video → Get Video Components → Video Depth Anything (depth, gray) → Vidlamp Stereo 3D → Create Video
(with the original audio) → Save Video.

## About Vidlamp

[Vidlamp](https://github.com/Stefanobeck/vidlamp) is a free Windows app that sits on top of ComfyUI and turns it into
a simple studio. Each job is a tool with a clear name ("Animate an image", "Edit an image with an instruction",
"Upscale and restore") and a short form: you give a photo, write a few words, press **Create**. Vidlamp builds the
workflow, runs it in your own ComfyUI and puts the result in a gallery. Images, videos, music and voices; everything
runs on your PC, and your files stay there.

Vidlamp uses these nodes in its stereoscopic 3D and 360 tools. We publish the nodes on their own so that anyone can use them in their workflows.

[Download Vidlamp](https://github.com/Stefanobeck/vidlamp/releases) ·
[Tutorials on YouTube](https://www.youtube.com/@tutorial3d) ·
[Support the project on Patreon](https://www.patreon.com/c/stefanobeck)
