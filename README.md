# DigitRescue

**[Open the live demo](https://digitrescue.onrender.com/)** · [Try the restoration studio](https://digitrescue.onrender.com/restoration)

The first visit after a period of inactivity can take a moment while the free Render service starts up.

**Restore. Recognize. Recover.**

DigitRescue is a Flask web application for restoring and recognizing degraded 28x28 handwritten digits using two TensorFlow/Keras models: a convolutional denoising autoencoder (`digitrescue_autoencoder.keras`) and a convolutional digit classifier (`digitrescue_cnn.keras`).

## Features

- **Home (`/`)**: Project overview, a before-and-after strip generated directly from real MNIST test digits across all five corruption types, and a three-step pipeline summary.
- **Restoration Studio** (`/restoration`) supports drawing, camera capture and batches of up to ten PNG or JPEG files. Use one input mode per batch. Each file can be up to 5 MB and 16 megapixels.
- **Number mode** separates a single row of 2–10 spaced digits. Try the sample number, then select a position to inspect the three highest CNN scores for each processing stage.
- **Comparison** includes a draggable before/after divider and downloadable PNG and PDF files for each result. Synthetic damage blends the original with the notebook corruption from 0% to 100%.
- **Theme and history** keep the color preference in browser storage and the last ten results in page memory. Reloading or clearing history removes the list. Server download links expire separately.
- **Model Performance (`/performance`)**: Reads CSV metrics exclusively from `results/` and displays held-out accuracy (`10,000` MNIST test images), PSNR comparisons, and autoencoder training/validation loss curves via locally served Chart.js (`static/js/chart.umd.min.js`). Missing records are displayed explicitly as `Not recorded`.
- **How It Works (`/how-it-works`)**: Hand-built SVG pipeline diagram and stage-by-stage technical breakdown matching the training notebooks.
- **About (`/about`)**: Problem statement, objectives, methodology, stack, applications, and future scope.

## Try it

1. Open the studio and choose **Number** and **Try a sample number**.
2. Press **Restore number**. The sample contains five clean MNIST digits in the order 72358.
3. Select each position to compare the input, classical filter and neural restoration. Download the whole row as a PNG or a comparison PDF.
4. To test camera capture, use HTTPS or localhost and grant access when prompted. Only the captured frame is submitted when you run restoration. Use a plain background and avoid including private information.

## Setup on Windows

```powershell
# 1. Clone and open the repository
git clone https://github.com/manjunath-2007/DigitRescue.git
cd DigitRescue

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Start the Flask server
python app.py
```

Open `http://127.0.0.1:5000` in your browser. Health check endpoint: `http://127.0.0.1:5000/health`.

## Docker and hosting

The Docker build exports the two checked-in Keras models to float32 LiteRT models and checks sample outputs against TensorFlow. The web image uses the smaller inference runtime. Local Python development still uses Keras by default.

```sh
docker build -t digitrescue .
docker run --rm -p 7860:7860 digitrescue
```

Visit `http://localhost:7860/restoration` and check `/health`. The container accepts a `PORT` environment variable. Keep one Gunicorn worker because download links point to its in-memory cache. The optional Render blueprint in `render.yaml` requests a free Docker web service with automatic deployments disabled. Creating a service is a separate step.

## Running Tests

```powershell
pytest -v tests/test_app.py
```

## Project Structure

```text
DigitRescue_Final_Project/
  app.py                                  # Flask application, upload validation, API & download routes
  pipeline.py                             # Model loading, OpenCV normalization, corruption & inference
  reports.py                              # Comparison PDF generation
  export_lite.py                          # Keras to LiteRT export and comparison
  requirements.txt                        # Local Python dependencies
  requirements-web.txt                    # Docker runtime dependencies
  README.md
  .gitignore
  models/
    digitrescue_cnn.keras                 # Trained Conv2D digit classifier
    digitrescue_autoencoder.keras         # T4-retrained Conv2D denoising autoencoder
  results/
    accuracy_comparison.csv               # Noisy, Preprocessed, AI Restored accuracy (%)
    psnr_comparison.csv                   # Noisy vs Restored PSNR (dB)
    summary_metrics.csv                   # Clean CNN accuracy and test-set count (10,000)
    autoencoder_training_history.csv      # 20-epoch train/validation loss, MAE, MSE
  templates/
    base.html
    index.html
    restoration.html
    performance.html
    how_it_works.html
    about.html
  static/
    css/style.css
    js/script.js
    js/studio.js
    js/chart.umd.min.js
    fonts/                                # Self-hosted Inter woff2 fonts
    images/                               # Real MNIST before/after strip PNGs & Studio screenshot
  DigitRescue_Autoencoder_Colab_T4.ipynb
  AutoDigit.ipynb
  tests/
    test_app.py
```

## How `results/` Is Used

The `/performance` route reads only from CSV files inside `results/` at request time without estimating or recomputing missing values:

- `summary_metrics.csv`: Clean CNN accuracy (`99.19%`) and test-set size (`10,000`).
- `accuracy_comparison.csv`: Held-out test accuracy for each of the five corruption types across Noisy, Preprocessed, and AI Restored outputs.
- `psnr_comparison.csv`: Mean PSNR (dB) before and after autoencoder restoration.
- `autoencoder_training_history.csv`: Per-epoch training and validation binary cross-entropy loss and MAE.
- `cnn_training_history.csv` is not present in `results/`, so the CNN Training & Validation Loss section displays `Not recorded`.

## Known Limits

- **Spaced numbers** require a single row and clear gaps. Touching digits, very faint strokes and heavy noise can change the detected digit count. Verify each position against the original. Reported MNIST scores apply to isolated digits.
- **28x28 vs. larger uploads**: 28x28 MNIST-style uploads pass directly to the models (inverted if white-background) without cropping; larger images are thresholded with Otsu, cropped, and centered into a 20x20 box inside 28x28.
- **Model confidence vs. accuracy**: Softmax probability (`Model confidence`) reflects per-image score distribution, not calibrated accuracy on out-of-distribution inputs.
- **In-memory downloads**: PNG and PDF results with download tokens are held in a bounded in-memory cache (last 64 requests) and expire when the server restarts.
