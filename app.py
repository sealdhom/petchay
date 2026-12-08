"""Pechay Leaf Restorer: a web app for the pechay inpainting GAN.

Upload a pechay photo, let the app find dark/brown spots automatically and/or paint over occlusions
(a finger, a twig, dirt, a hole), and the GAN generates clean, healthy leaf texture in those areas.
Only the damaged area changes; the rest of the photo is kept exactly.

Model file (the app looks in model/, then next to this script, or in the folder named by PECHAY_MODEL_DIR):
    best_generator.onnx   preferred: runs with the small ONNX Runtime library (fits Render's free plan)
    best_generator.pt     fallback: needs PyTorch installed (pip install torch)
If the file is not in the repository, set the MODEL_URL environment variable to a direct download link
(for example a GitHub Release asset) and the app downloads it at start-up.

Run locally:  python app.py            (add --share for a temporary public link)
On Render:    the app listens on 0.0.0.0:$PORT automatically.
"""
import os
import sys
import tempfile
import time
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps

import gradio as gr

try:  # iPhone photos (HEIC)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pechay_utils as pu  # noqa: E402

MODEL_DIRS = [d for d in (os.environ.get('PECHAY_MODEL_DIR'), os.path.join(HERE, 'model'), HERE) if d]
IMG_SIZE = 256          # the GAN's working resolution (must match training)
MAX_SIDE = 2048         # photos are downsized to this for painting and for the full-resolution result
BRUSH_COLOR = '#FF00FF'

# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
_model = {}


def find_weights():
    """Return the path of best_generator.onnx (preferred) or best_generator.pt, downloading it if needed."""
    for name in ('best_generator.onnx', 'best_generator.pt'):
        for d in MODEL_DIRS:
            p = os.path.join(d, name)
            if os.path.exists(p) and os.path.getsize(p) > 1024:
                return p
    url = os.environ.get('MODEL_URL', '').strip()
    if url:
        name = 'best_generator.pt' if url.split('?')[0].endswith('.pt') else 'best_generator.onnx'
        dest = os.path.join(HERE, 'model', name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print(f'Downloading the model from MODEL_URL to {dest} ...', flush=True)
        tmp = dest + '.part'
        urllib.request.urlretrieve(url, tmp)
        if os.path.getsize(tmp) < 1024 * 1024:
            os.remove(tmp)
            raise RuntimeError('MODEL_URL did not return the model file (download was smaller than 1 MB). '
                               'Use a direct download link, e.g. a GitHub Release asset URL.')
        os.replace(tmp, dest)
        return dest
    raise FileNotFoundError('Model not found. Put best_generator.onnx in the model/ folder, '
                            'or set the MODEL_URL environment variable.')


def get_model():
    """Load the generator once. Returns a function run(x, m) -> output, all float32 NCHW numpy arrays."""
    if 'run' not in _model:
        path = find_weights()
        if path.endswith('.onnx'):
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.environ.get('ORT_THREADS', '1'))   # Render free = 0.1 CPU
            sess = ort.InferenceSession(path, sess_options=opts, providers=['CPUExecutionProvider'])
            names = [i.name for i in sess.get_inputs()]     # (image, mask) in that order

            def run(x, m):
                return sess.run(None, {names[0]: x, names[1]: m})[0]
            _model.update(run=run, device='CPU (ONNX Runtime)')
        else:
            import torch
            from gan_model import load_generator
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            G = load_generator(path, device)

            def run(x, m):
                with torch.no_grad():
                    return G(torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)).cpu().numpy()
            _model.update(run=run, device=f'{device.upper()} (PyTorch)')
        _model['path'] = path
    return _model['run']


def gan_generate(small_rgb, mask01):
    """small_rgb: 256x256x3 uint8, mask01: 256x256 float {0,1} (1 = fill). Returns the raw GAN output, uint8."""
    run = get_model()
    x = (small_rgb.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None].copy()
    m = mask01.astype(np.float32)[None, None].copy()
    out = np.clip(run(x, m)[0], -1, 1).transpose(1, 2, 0)
    return ((out + 1.0) * 127.5).round().astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------------------------
def open_photo(path):
    """Any photo file (JPG/PNG/HEIC/...) -> upright RGB PIL image, at most MAX_SIDE pixels on its long side."""
    im = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return im


def painted_mask(editor_value):
    """Boolean HxW mask of the pixels the user painted in the image editor (same size as the background)."""
    bg = editor_value['background']
    w, h = bg.size
    mask = np.zeros((h, w), bool)
    for layer in editor_value.get('layers') or []:
        if layer is None or layer.mode != 'RGBA':
            continue
        alpha = np.asarray(layer)[..., 3]
        if alpha.min() == 255:          # no transparency information in this layer
            continue
        if layer.size != bg.size:
            alpha = np.asarray(Image.fromarray(alpha).resize(bg.size, Image.NEAREST))
        mask |= alpha > 0
    comp = editor_value.get('composite')
    if not mask.any() and comp is not None:
        # fallback: pixels where the composite shows the (fixed) magenta brush but the photo does not
        c = np.asarray(comp.convert('RGB').resize(bg.size, Image.NEAREST)).astype(np.int16)
        b = np.asarray(bg.convert('RGB')).astype(np.int16)
        magenta = (c[..., 0] > 180) & (c[..., 1] < 110) & (c[..., 2] > 180)
        mask |= magenta & (np.abs(c - b).sum(axis=2) > 60)
    return mask


def to_model_square(mask_bool, photo_size):
    """Full-size boolean mask -> 256x256 float {0,1} mask on the padded square, like the photo."""
    m = Image.fromarray(mask_bool.astype(np.uint8) * 255)
    if m.size != photo_size:
        m = m.resize(photo_size, Image.NEAREST)
    sq, _ = pu.pad_to_square(m)                     # mode L pads with 0 (= keep)
    small = np.asarray(sq.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR))
    return (small > 25).astype(np.float32)          # low threshold keeps thin brush strokes


def overlay_mask(rgb, mask01, color=(255, 0, 255), alpha=0.55):
    out = rgb.astype(np.float32).copy()
    sel = mask01 > 0
    out[sel] = (1 - alpha) * out[sel] + alpha * np.array(color, np.float32)
    edge = cv2.morphologyEx(sel.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out[edge] = color
    return out.astype(np.uint8)


def restore_image(photo, user_mask, auto_detect=True, sensitivity=0.6, brown=True, holes=False, grow=3,
                  generate=None):
    """Core pipeline (no UI). photo: RGB PIL. user_mask: bool HxW or None.
    Returns dict(result, overlay, model_view, mask01, mask_area, seconds)."""
    generate = generate or gan_generate
    sq, (x0, y0) = pu.pad_to_square(photo)
    S = sq.width
    small = np.asarray(sq.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS))

    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.float32)
    if auto_detect:
        mask = np.maximum(mask, pu.detect_damage_mask(small, float(sensitivity), bool(brown), bool(holes)))
    if user_mask is not None and user_mask.any():
        mask = np.maximum(mask, to_model_square(user_mask, photo.size))
    if grow and mask.any():
        k = 2 * int(grow) + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # never touch the padding around the photo
    pad = np.zeros((S, S), np.uint8)
    pad[y0:y0 + photo.height, x0:x0 + photo.width] = 255
    inside = np.asarray(Image.fromarray(pad).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)) > 0
    mask = (mask * inside).astype(np.float32)
    if not mask.any():
        return None

    t0 = time.perf_counter()
    gen = generate(small, mask)
    seconds = time.perf_counter() - t0

    model_view = np.where(mask[..., None] > 0, gen, small).astype(np.uint8)
    gen_full = Image.fromarray(gen).resize((S, S), Image.BICUBIC)
    m_full = Image.fromarray((mask * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)
    m_full = m_full.filter(ImageFilter.GaussianBlur(max(1, S / 512)))
    result = Image.composite(gen_full, sq, m_full).crop((x0, y0, x0 + photo.width, y0 + photo.height))
    return dict(result=result, overlay=Image.fromarray(overlay_mask(small, mask)),
                model_view=Image.fromarray(model_view), mask01=mask, seconds=seconds,
                mask_area=float(mask[inside].mean()))


# ----------------------------------------------------------------------------------------------
# UI callbacks
# ----------------------------------------------------------------------------------------------
def on_upload(file_path):
    if not file_path:
        return None
    try:
        im = open_photo(file_path)
    except Exception as e:  # unreadable file
        raise gr.Error(f'Could not open this file as a photo ({e}).')
    return {'background': im, 'layers': [], 'composite': im}


def on_restore(editor_value, file_path, auto_detect, sensitivity, brown, holes, grow):
    if editor_value and editor_value.get('background') is not None:
        bg = editor_value['background'].convert('RGB')
        user_mask = painted_mask(editor_value)
    elif file_path:
        # the photo was uploaded but has not appeared in the paint box yet (slow server): use the file directly
        try:
            bg = open_photo(file_path)
        except Exception as e:
            raise gr.Error(f'Could not open this file as a photo ({e}).')
        user_mask = np.zeros((bg.height, bg.width), bool)
    else:
        raise gr.Error('Upload a pechay photo first (step 1), then click Restore leaf.')
    photo = bg.copy()
    photo.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    try:
        out = restore_image(photo, user_mask, auto_detect, sensitivity, brown, holes, grow)
    except (FileNotFoundError, RuntimeError) as e:
        raise gr.Error(str(e))
    if out is None:
        raise gr.Error('Nothing to repair: no spots were detected and nothing was painted. '
                       'Paint over the occluded area, or raise the spot sensitivity.')

    path = os.path.join(tempfile.mkdtemp(), 'pechay_restored.png')
    out['result'].save(path)
    painted = 'yes' if user_mask.any() else 'no'
    note = ''
    if out['mask_area'] > 0.25:
        note = ('\n\n**Note:** more than 25% of the photo was masked. Large areas are hard for the model, '
                'so the fill may look blurry or have wrong veins.')
    info = (f"**Repaired area:** {out['mask_area']:.1%} of the photo &nbsp;·&nbsp; "
            f"**Painted by you:** {painted} &nbsp;·&nbsp; "
            f"**GAN time:** {out['seconds'] * 1000:.0f} ms on {_model.get('device', 'CPU')}{note}")
    return out['result'], out['overlay'], out['model_view'], path, info


# ----------------------------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------------------------
CSS = """
#title {text-align:center; margin-bottom:0}
#subtitle {text-align:center; color:#4b5563; margin-top:4px}
.step-label {font-weight:600}
footer {display:none !important}
"""

INTRO = """
<h1 id="title">Pechay Leaf Restorer</h1>
<p id="subtitle">Generative inpainting with a gated-convolution GAN: upload a damaged or occluded pechay photo
and get a clean, healthy-looking leaf back.</p>
"""

HOW_TO = """
**How to use**
1. Upload a photo of a pechay leaf (JPG, PNG or iPhone HEIC). Single leaves on a plain background work best.
2. Dark and brown spots are found automatically. For anything else (a finger, a twig, dirt, a hole),
   **paint over it with the magenta brush**. Painting a little past the edges helps.
3. Click **Restore leaf**. Only the marked areas are regenerated; the rest of the photo is untouched.
"""

ABOUT = """
**About the model.** A U-Net generator with gated convolutions (DeepFill v2 style) and a dilated bottleneck,
trained adversarially against an SN-PatchGAN discriminator with L1 and VGG perceptual losses, on our own
photos of healthy pechay leaves. It works at 256×256; the repaired area is upscaled and blended into the
full-resolution photo.

**Limitations.** The model invents plausible healthy texture; it does not recover what was really under the
damage, so results must not be used as evidence of a leaf's true condition. Large masked areas (over 25%)
and leaf edges get blurrier fills. Automatic detection is colour-based: it can miss pale or yellow lesions
and cannot recognise foreign objects, so paint those yourself. Trained only on single leaves on light cloth.
"""


def build_demo():
    theme = gr.themes.Soft(primary_hue='green', secondary_hue='lime', neutral_hue='slate')
    with gr.Blocks(theme=theme, css=CSS, title='Pechay Leaf Restorer') as demo:
        gr.HTML(INTRO)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                upload = gr.File(label='1. Upload a pechay photo', type='filepath',
                                 file_types=['image', '.heic', '.heif'])
                editor = gr.ImageEditor(
                    label='2. Paint over occlusions (optional)', type='pil', image_mode='RGBA',
                    sources=('upload', 'clipboard'), layers=False, transforms=(), height=520,
                    brush=gr.Brush(default_size=28, colors=[BRUSH_COLOR], default_color=BRUSH_COLOR,
                                   color_mode='fixed'),
                    eraser=gr.Eraser(default_size=28))
                with gr.Accordion('3. Spot detection settings', open=False):
                    auto = gr.Checkbox(value=True, label='Automatically detect dark and brown spots')
                    sens = gr.Slider(0.3, 0.9, value=0.6, step=0.05,
                                     label='Spot sensitivity (higher catches fainter spots, '
                                           'lower ignores dark-green areas)')
                    brown = gr.Checkbox(value=True, label='Include brown / rust spots')
                    holes = gr.Checkbox(value=False, label='Include holes (background showing through the leaf)')
                    grow = gr.Slider(0, 12, value=3, step=1, label='Grow the mask edges (pixels at 256 px)')
                run = gr.Button('Restore leaf', variant='primary', size='lg')
                gr.Markdown(HOW_TO)
            with gr.Column(scale=1):
                result = gr.Image(label='Restored pechay', type='pil', format='png', height=520,
                                  show_download_button=True)
                info = gr.Markdown()
                with gr.Row():
                    overlay = gr.Image(label='Repaired area (magenta)', type='pil', height=240)
                    model_view = gr.Image(label='GAN output (256 px)', type='pil', height=240)
                download = gr.File(label='Download the full-resolution result')
        ex_dir = os.path.join(HERE, 'examples')
        if os.path.isdir(ex_dir):
            ex = sorted(os.path.join(ex_dir, f) for f in os.listdir(ex_dir)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.heic')))
            if ex:
                gr.Examples(examples=[[p] for p in ex], inputs=[upload], label='Example photos')
        with gr.Accordion('About the model and its limitations', open=False):
            gr.Markdown(ABOUT)

        upload.change(on_upload, inputs=upload, outputs=editor)
        run.click(on_restore, inputs=[editor, upload, auto, sens, brown, holes, grow],
                  outputs=[result, overlay, model_view, download, info])
    return demo


def launch_options(argv=None, env=None):
    """Where to listen: Render (and most hosts) give a PORT variable and need 0.0.0.0; locally use 127.0.0.1:7860."""
    argv = sys.argv if argv is None else argv
    env = os.environ if env is None else env
    on_host = 'PORT' in env
    return dict(server_name=env.get('HOST', '0.0.0.0' if on_host else '127.0.0.1'),
                server_port=int(env.get('PORT', 7860)),
                share='--share' in argv and not on_host)


if __name__ == '__main__':
    try:
        get_model()
        print(f'Model loaded from {_model["path"]} on {_model["device"]}', flush=True)
    except Exception as e:
        print(f'WARNING: model not loaded yet ({e}). The page will show an error until the model is in place.',
              flush=True)
    build_demo().queue(default_concurrency_limit=1).launch(**launch_options())
