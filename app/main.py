import base64, io, json, os
from pathlib import Path
from typing import Optional
import numpy as np
import rasterio
from rasterio.enums import Resampling
from PIL import Image
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from tensorflow import keras
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH", str(BACKEND_DIR / "model" / "thin_cloud_segmentation_model.keras")
    )
)
METRICS_PATH = BACKEND_DIR / "evaluation_metrics.json"
IMAGE_SIZE = 256
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
origins = [
    x.strip()
    for x in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
    if x.strip()
]

app = FastAPI(
    title="Thin Cloud Segmentation API",
    description="CNN inference for thin-cloud segmentation in Sentinel-2 GeoTIFF imagery.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174",
        "https://thin-cloud-segmentation-backend.onrender.com/"
    ],
    # allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
_model = None
_model_error: Optional[str] = None


def get_model():
    global _model, _model_error
    if _model is not None:
        return _model
    if not MODEL_PATH.exists():
        _model_error = f"Model file not found: {MODEL_PATH}"
        return None
    try:
        # compile=False avoids needing the notebook's custom training loss for inference.
        _model = keras.models.load_model(MODEL_PATH, compile=False)
        _model_error = None
        return _model
    except Exception as exc:
        _model_error = str(exc)
        return None


def png_data_url(array: np.ndarray, mode="RGB"):
    buf = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode=mode).save(
        buf, format="PNG", optimize=True
    )
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def stretch_rgb(rgb):
    out = np.zeros_like(rgb, dtype=np.float32)
    for c in range(3):
        band = rgb[..., c]
        valid = np.isfinite(band)
        if valid.any():
            lo, hi = np.percentile(band[valid], [2, 98])
            if hi <= lo:
                hi = lo + 1e-6
            out[..., c] = np.clip((band - lo) / (hi - lo), 0, 1)
    return (out * 255).astype(np.uint8)


@app.get("/")
def root():
    return {
        "name": "Thin Cloud Segmentation API",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    model = get_model()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "model_error": _model_error,
        "expected_input": [IMAGE_SIZE, IMAGE_SIZE, 3],
        "expected_channels": ["B04 red", "B03 green", "B02 blue"],
        "thin_cloud_label": 2,
    }


@app.get("/api/evaluation")
def evaluation():
    if not METRICS_PATH.exists():
        return {
            "available": False,
            "message": "No measured evaluation_metrics.json found. Add actual Kaggle test results; do not enter estimated metrics.",
            "metrics": {},
        }
    try:
        return {
            "available": True,
            "metrics": json.loads(METRICS_PATH.read_text(encoding="utf-8")),
        }
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Could not read evaluation metrics: {exc}"
        )


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    red_band: int = Form(int(os.getenv("RED_BAND", "4"))),
    green_band: int = Form(int(os.getenv("GREEN_BAND", "3"))),
    blue_band: int = Form(int(os.getenv("BLUE_BAND", "2"))),
    reflectance_scale: float = Form(10000.0),
    threshold: float = Form(0.5),
):
    if not file.filename or not file.filename.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg")):
        raise HTTPException(
            status_code=400, detail="Upload a GeoTIFF file (.tif or .tiff) or image file (.jpg or .jpeg)."
        )
    if reflectance_scale <= 0 or not 0 < threshold < 1:
        raise HTTPException(
            status_code=400,
            detail="Reflectance scale must be positive and threshold must be between 0 and 1.",
        )
    if min(red_band, green_band, blue_band) < 1:
        raise HTTPException(
            status_code=400, detail="Band indexes are 1-based and must be at least 1."
        )
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"File exceeds the {MAX_UPLOAD_MB} MB upload limit."
        )
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    model = get_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model unavailable. Add the trained .keras file at {MODEL_PATH}. Details: {_model_error}",
        )
    
    try:
        filename = file.filename.lower()

        if filename.endswith((".jpg", ".jpeg", ".png")):
            # JPG / PNG processing
            pil_image = Image.open(io.BytesIO(contents)).convert("RGB")

            width, height = pil_image.size

            if min(width, height) < 2:
                raise HTTPException(
                    status_code=400,
                    detail="Image dimensions are too small."
                )

            # Resize to model input dimensions
            resized = pil_image.resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                Image.Resampling.BILINEAR
            )

            # RGB values: 0-255 -> 0-1
            rgb_array = np.asarray(resized, dtype=np.float32)

            model_input = rgb_array / 255.0

            # Create preview
            preview_scale = min(1.0, 1024.0 / max(width, height))
            preview_w = max(1, int(width * preview_scale))
            preview_h = max(1, int(height * preview_scale))

            preview = pil_image.resize(
                (preview_w, preview_h),
                Image.Resampling.BILINEAR
            )

            rgb_preview = np.asarray(preview, dtype=np.uint8)

            band_count = 3
            crs = None
            selected_bands = {
                "red": "R",
                "green": "G",
                "blue": "B"
            }

        elif filename.endswith((".tif", ".tiff")):
            # GeoTIFF processing
            with rasterio.MemoryFile(contents) as memfile:
                with memfile.open() as src:

                    if max(red_band, green_band, blue_band) > src.count:
                        raise HTTPException(
                            status_code=400,
                            detail=f"GeoTIFF has {src.count} bands."
                        )

                    width, height = src.width, src.height

                    if min(width, height) < 2:
                        raise HTTPException(
                            status_code=400,
                            detail="Raster dimensions are too small."
                        )

                    raw = src.read(
                        [red_band, green_band, blue_band],
                        out_shape=(3, IMAGE_SIZE, IMAGE_SIZE),
                        resampling=Resampling.bilinear,
                        masked=True
                    )

                    rgb_dn = np.moveaxis(
                        np.ma.filled(raw, 0).astype(np.float32),
                        0, -1
                    )

                    model_input = np.clip(
                        rgb_dn / float(reflectance_scale),
                        0, 1
                    ).astype(np.float32)

                    preview_scale = min(
                        1.0, 1024.0 / max(width, height)
                    )

                    preview_w = max(1, int(width * preview_scale))
                    preview_h = max(1, int(height * preview_scale))

                    display = src.read(
                        [red_band, green_band, blue_band],
                        out_shape=(3, preview_h, preview_w),
                        resampling=Resampling.bilinear,
                        masked=True
                    )

                    display_rgb = np.moveaxis(
                        np.ma.filled(display, 0).astype(np.float32),
                        0, -1
                    )

                    rgb_preview = stretch_rgb(display_rgb)

                    band_count = src.count
                    crs = str(src.crs) if src.crs else None

                    selected_bands = {
                        "red": red_band,
                        "green": green_band,
                        "blue": blue_band
                    }

        else:
            raise HTTPException(
                status_code=400,
                detail="Supported formats: TIFF, JPG, JPEG and PNG."
            )

        if not np.isfinite(model_input).all():
            raise HTTPException(
                status_code=400,
                detail="Image contains invalid pixel values."
            )

        # CNN prediction
        prediction = model.predict(
            model_input[None, ...],
            verbose=0
        )

        if prediction.ndim != 4 or prediction.shape[-1] != 1:
            raise ValueError(
                f"Expected model output (1,H,W,1), got {prediction.shape}."
            )

        probability = np.clip(prediction[0, ..., 0], 0, 1)

        print("\n========== MODEL DEBUG ==========")

        print("Minimum:", float(probability.min()))
        print("Maximum:", float(probability.max()))
        print("Mean:", float(probability.mean()))
        print("Std:", float(probability.std()))

        for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.75]:
            percentage = float(
                (probability >= t).mean() * 100
            )
            print(f"Pixels above {t}: {percentage:.2f}%")

        print("=================================\n")

        mask_small = probability >= threshold

        # Resize mask for preview
        mask_preview = np.asarray(
            Image.fromarray(
                mask_small.astype(np.uint8) * 255,
                mode="L"
            ).resize(
                (preview_w, preview_h),
                Image.Resampling.NEAREST
            )
        )

        # Create overlay
        selected = mask_preview > 0
        overlay = rgb_preview.copy()

        overlay[selected] = (
            0.55 * overlay[selected].astype(np.float32)
            + 0.45 * np.array([35, 155, 235], dtype=np.float32)
        ).astype(np.uint8)

        cloud_fraction = float(mask_small.mean())
        mean_probability = float(probability.mean())

        positive_confidence = (
            float(probability[mask_small].mean())
            if mask_small.any() else 0.0
        )

        return {
            "filename": file.filename,
            "raster": {
                "width": width,
                "height": height,
                "band_count": band_count,
                "crs": crs,
                "selected_bands": selected_bands,
                "preview_width": preview_w,
                "preview_height": preview_h
            },
            "prediction": {
                "threshold": threshold,
                "predicted_thin_cloud_percent": round(
                    cloud_fraction * 100, 3
                ),
                "mean_probability_percent": round(
                    mean_probability * 100, 3
                ),
                "mean_probability_on_predicted_cloud_percent": round(
                    positive_confidence * 100, 3
                ),
                "note": (
                    "Prediction summaries only; not ground-truth "
                    "accuracy, F1, IoU or Dice."
                )
            },
            "images": {
                "rgb": png_data_url(rgb_preview),
                "mask": png_data_url(mask_preview, "L"),
                "overlay": png_data_url(overlay)
            }
        }

    except HTTPException:
        raise

    except rasterio.errors.RasterioError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read GeoTIFF: {exc}"
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {exc}"
        )

    # try:
    #     with rasterio.MemoryFile(contents) as memfile:
    #         with memfile.open() as src:
    #             if max(red_band, green_band, blue_band) > src.count:
    #                 raise HTTPException(
    #                     status_code=400,
    #                     detail=f"GeoTIFF has {src.count} bands; requested band {max(red_band, green_band, blue_band)}.",
    #                 )
    #             width, height = src.width, src.height
    #             if min(width, height) < 2:
    #                 raise HTTPException(
    #                     status_code=400, detail="GeoTIFF dimensions are too small."
    #                 )
    #             # Match notebook input size and channel order. Band indexes are user-configurable.
    #             raw = src.read(
    #                 [red_band, green_band, blue_band],
    #                 out_shape=(3, IMAGE_SIZE, IMAGE_SIZE),
    #                 resampling=Resampling.bilinear,
    #                 masked=True,
    #             )
    #             rgb_dn = np.moveaxis(np.ma.filled(raw, 0).astype(np.float32), 0, -1)
    #             model_input = np.clip(rgb_dn / float(reflectance_scale), 0, 1).astype(
    #                 np.float32
    #             )
    #             if not np.isfinite(model_input).all():
    #                 raise HTTPException(
    #                     status_code=400, detail="GeoTIFF contains invalid pixel values."
    #                 )
    #             prediction = model.predict(model_input[None, ...], verbose=0)
    #             if prediction.ndim != 4 or prediction.shape[-1] != 1:
    #                 raise ValueError(
    #                     f"Expected model output (1,H,W,1), got {prediction.shape}."
    #                 )
    #             probability = np.clip(prediction[0, ..., 0], 0, 1)
    #             mask_small = probability >= threshold
    #             # Limit preview size for a compact response.
    #             scale = min(1.0, 1024.0 / max(width, height))
    #             preview_w, preview_h = max(1, int(width * scale)), max(
    #                 1, int(height * scale)
    #             )
    #             display = src.read(
    #                 [red_band, green_band, blue_band],
    #                 out_shape=(3, preview_h, preview_w),
    #                 resampling=Resampling.bilinear,
    #                 masked=True,
    #             )
    #             display_rgb = np.moveaxis(
    #                 np.ma.filled(display, 0).astype(np.float32), 0, -1
    #             )
    #             rgb_preview = stretch_rgb(display_rgb)
    #             mask_preview = np.asarray(
    #                 Image.fromarray(mask_small.astype(np.uint8) * 255, mode="L").resize(
    #                     (preview_w, preview_h), Image.Resampling.NEAREST
    #                 )
    #             )
    #             selected = mask_preview > 0
    #             overlay = rgb_preview.copy()
    #             overlay[selected] = (
    #                 0.55 * overlay[selected].astype(np.float32)
    #                 + 0.45 * np.array([35, 155, 235], dtype=np.float32)
    #             ).astype(np.uint8)
    #             cloud_fraction = float(mask_small.mean())
    #             mean_probability = float(probability.mean())
    #             positive_confidence = (
    #                 float(probability[mask_small].mean()) if mask_small.any() else 0.0
    #             )
    #             return {
    #                 "filename": file.filename,
    #                 "raster": {
    #                     "width": width,
    #                     "height": height,
    #                     "band_count": src.count,
    #                     "crs": str(src.crs) if src.crs else None,
    #                     "selected_bands": {
    #                         "red": red_band,
    #                         "green": green_band,
    #                         "blue": blue_band,
    #                     },
    #                     "preview_width": preview_w,
    #                     "preview_height": preview_h,
    #                 },
    #                 "prediction": {
    #                     "threshold": threshold,
    #                     "predicted_thin_cloud_percent": round(cloud_fraction * 100, 3),
    #                     "mean_probability_percent": round(mean_probability * 100, 3),
    #                     "mean_probability_on_predicted_cloud_percent": round(
    #                         positive_confidence * 100, 3
    #                     ),
    #                     "note": "Prediction summaries only; not ground-truth accuracy, F1, IoU or Dice.",
    #                 },
    #                 "images": {
    #                     "rgb": png_data_url(rgb_preview),
    #                     "mask": png_data_url(mask_preview, "L"),
    #                     "overlay": png_data_url(overlay),
    #                 },
    #             }
    # except HTTPException:
    #     raise
    # except rasterio.errors.RasterioError as exc:
    #     raise HTTPException(status_code=400, detail=f"Could not read GeoTIFF: {exc}")
    # except Exception as exc:
    #     raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")
