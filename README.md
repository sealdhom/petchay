# Pechay Leaf Restorer

A web app for our pechay inpainting GAN. Upload a pechay photo, mark the damaged or occluded area
(dark/brown spots are found automatically; paint over fingers, twigs, dirt or holes), and the GAN
generates clean, healthy leaf texture there. Only the marked area changes.

Built with Gradio. The GAN runs with ONNX Runtime, so it fits in Render's free plan (512 MB RAM).

## Project files

| File | What it is |
|---|---|
| `app.py` | the web app |
| `gan_model.py` | GAN generator architecture (same as the training notebook) |
| `pechay_utils.py` | preprocessing and automatic spot detection (same as the training notebook) |
| `model/best_generator.onnx` | **the trained model: you add this** (step 1) |
| `export_to_onnx.ipynb` | Colab notebook that makes `best_generator.onnx` from `best_generator.pt` |
| `requirements.txt` | Python packages Render installs |
| `render.yaml` | Render settings (free web service, Python 3.11, start command) |
| `.python-version` | tells Render to use Python 3.11 |
| `examples/` | example photos shown on the page (add or remove freely) |

---

## Step 1. Convert the trained GAN to ONNX (Google Colab, about 2 minutes)

1. Open `export_to_onnx.ipynb` in Google Colab (File > Upload notebook), **in the same Google account
   that trained the GAN**.
2. Run all cells. It reads `MyDrive/pechay_inpainting/models/gan/best_generator.pt`, checks that the
   ONNX version gives the same output, and downloads `best_generator.onnx`.
3. Put that file in this project's `model/` folder: `model/best_generator.onnx`.

## Step 2. Put the project on GitHub

Check the size of `best_generator.onnx` first.

**Option A: the file is 25 MB or smaller.**
1. On github.com, click **New repository**, name it e.g. `pechay-leaf-restorer`, and create it.
2. Click **uploading an existing file**, drag in **everything inside this folder** (including the `model`
   and `examples` folders), and click **Commit changes**.

**Option A2: the file is bigger than 25 MB (the GitHub website's upload limit).**
Use **GitHub Desktop** (or `git` on the command line), which accepts files up to 100 MB:
clone the empty repository, copy this folder's contents into it, then **Commit** and **Push**.

**Option B: keep the model out of the repository.**
1. Upload the project without the model file (as in Option A).
2. In the repository, go to **Releases > Create a new release**, give it a tag such as `v1`, attach
   `best_generator.onnx`, and publish. Release files can be up to 2 GB.
3. Right-click the attached file and copy its link. It looks like
   `https://github.com/<you>/pechay-leaf-restorer/releases/download/v1/best_generator.onnx`.
4. In Step 3, add an environment variable `MODEL_URL` with that link. The app downloads the model
   when it starts.

> Hidden files: if your computer hides files whose names start with a dot, `.python-version` and
> `.gitignore` may not get uploaded. That is fine when you deploy with the Blueprint below, because
> `render.yaml` also sets the Python version.

## Step 3. Deploy on Render

**Easiest: Blueprint (uses `render.yaml`).**
1. Sign in at render.com with your GitHub account.
2. Click **New > Blueprint**, pick your repository, and click **Apply**.
3. (Option B only) Open the new service > **Environment** > **Add Environment Variable**:
   `MODEL_URL` = the release link. Save; Render redeploys.

**Or by hand: New > Web Service.**
- Repository: your repository
- Language / Runtime: **Python 3**
- Build command: `pip install -r requirements.txt`
- Start command: `python app.py`
- Instance type: **Free**
- Environment variables: `PYTHON_VERSION` = `3.11.11` (and `MODEL_URL` for Option B)

The first build takes a few minutes. When the log shows `Model loaded from ...` and
`Running on local URL: http://0.0.0.0:...`, open the `https://<name>.onrender.com` address at the top
of the service page.

## Good to know

- **Free plan sleep:** the service sleeps after 15 minutes without visitors. The next visit wakes it
  up, which can take about a minute. Open the site a few minutes before a presentation.
- **Speed:** the free plan has a small share of one CPU, so restoring a photo can take several seconds.
- **Updates:** every push to GitHub redeploys the site automatically.

## Troubleshooting

| Log or page message | Fix |
|---|---|
| `Model not found. Put best_generator.onnx in the model/ folder...` | The model file is missing: do Step 1 and commit `model/best_generator.onnx`, or set `MODEL_URL` (Option B). |
| `MODEL_URL did not return the model file` | The link is not a direct download. Use the GitHub Release file link, not a Google Drive link. |
| `Ran out of memory` / service restarts | Make sure the model is the `.onnx` file. A `.pt` file needs PyTorch, which does not fit in 512 MB. |
| Errors mentioning `audioop` or Python 3.13/3.14 | Python version not set: add `PYTHON_VERSION` = `3.11.11` under Environment. |
| `No open ports detected` | The start command must be `python app.py` (the app reads Render's `PORT` itself). |

## Run on your own computer

```
pip install -r requirements.txt
python app.py          # http://127.0.0.1:7860
python app.py --share  # also prints a temporary public link
```

## Limitations

The model invents plausible healthy texture; it does not recover what was really under the damage,
so results must not be used as evidence of a leaf's true condition. Large masked areas (over 25%)
and leaf edges get blurrier fills. It was trained only on single pechay leaves on light cloth, at 256 px.
