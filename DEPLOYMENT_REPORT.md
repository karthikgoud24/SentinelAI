# SentinelAI Deployment Report

## Summary

The backend has been made production-oriented and the Render free plan is configured to keep the TensorFlow currency model disabled on the main lightweight backend by default. Currency inference can be enabled locally or delegated to a separate inference service.

The repository does not currently contain a verified TensorFlow/Python 3.11 environment on this machine, so the Keras 3 H5 weights could not be loaded locally. This is not hidden: the main backend starts without TensorFlow and reports currency readiness accurately.

## Artifact audit

- `app/currency_detection/artifacts/currency_model.weights.h5`:
  - 134.88 MB
  - H5 top-level groups: `layers`, `optimizer`, `vars`
  - no `model_config` attribute
  - identified as a weights-only Keras 3 checkpoint
- `app/currency_detection/artifacts/currency_model.h5`:
  - 134.74 MB
  - full H5 model with `model_config`
  - generated with Keras 3.15.0
- `app/currency_detection/artifacts/currency_model_final.h5`:
  - 45.54 MB
  - full H5 model with `model_config`
  - generated with Keras 3.15.0
- `app/ml/artifacts/fraud_model.joblib`: 84 KB, existing trained fraud pipeline

The weights-only artifact is the intended production choice only after loading under a reconstructed architecture. The original H5 artifacts are retained and are never renamed or overwritten.

## Selected dependency versions

- Python: 3.11
- TensorFlow CPU: 2.20.0
- Keras: 3.12.0
- NumPy: 1.26.4
- scikit-learn: 1.5.2
- pandas: 2.2.3
- joblib: 1.4.2
- FastAPI: 0.115.0
- Pydantic: 2.9.2
- Uvicorn: 0.30.6
- OpenCV: 4.8.1.78
- HTTPX: 0.27.2

Keras 2 and a separate Keras 3 installation are not mixed. TensorFlow 2.20 provides the Keras 3 runtime.

## Files modified

- `app/api/main.py`
- `app/api/db.py`
- `app/currency_detection/classifier.py`
- `app/currency_detection/inference.py`
- `app/currency_detection/live_pipeline.py`
- `app/currency_detection/model.py`
- `app/currency_detection/tracker.py`
- `app/ml/model.py`
- `app/rule_engine/rules.py`
- `app/ocr/extract.py`
- `requirements.txt`
- `Dockerfile`
- `.gitignore`
- `.dockerignore`
- `frontend/src/lib/api.ts`
- `frontend/package.json`
- `frontend/package-lock.json`
- `tests/test_pipeline.py`

## Files created

- `.env.example`
- `frontend/.env.example`
- `render.yaml`
- `tests/test_api.py`
- `DEPLOYMENT_REPORT.md`

## Major fixes

- Removed eager duplicate currency model initialization.
- Lazy-loads one live currency tracker and one classifier only when currency is enabled.
- Uses a lock around shared live/tracking state and isolates uploaded-image state.
- Adds bounded image/PDF upload sizes and MIME/extension validation.
- Rewrites temporary upload cleanup with `Path.unlink(missing_ok=True)`.
- Limits in-memory image processing and uses `cv2.imdecode`.
- Adds explicit CORS origins through `CORS_ORIGINS`.
- Adds `/health` readiness fields for fraud and currency.
- Preserves existing API route paths and response fields.
- Removes Docker build-time fraud-model retraining.
- Adds TensorFlow thread limits.
- Uses a production Uvicorn command and Render `PORT`.
- Frontend API base URL now uses `VITE_API_BASE_URL` and no production localhost dependency.
- Frontend WebSocket URL is derived from the API base.
- SQLite writes are protected with a lock.

## Memory architecture

The 512 MB Render free instance cannot be assumed sufficient for TensorFlow plus EfficientNetB3. The default `render.yaml` sets `CURRENCY_MODEL_ENABLED=false`; the main backend remains lightweight and continues fraud/message functionality.

For currency inference, use one of:

1. Larger paid backend instance: set `CURRENCY_MODEL_ENABLED=true`.
2. Separate inference service: set `CURRENCY_INFERENCE_URL=https://.../` on the main backend and deploy the currency service with TensorFlow and the two model artifacts.

The backend does not report delegated currency as ready merely because an URL is configured; actual readiness is verified when a currency endpoint is used.

## Render deployment

1. Push the repository to GitHub.
2. In Render, create a Docker Web Service from the repository.
3. Set:
   - `CURRENCY_MODEL_ENABLED=false`
   - `CURRENCY_INFERENCE_URL=` unless an inference service is available
   - `CORS_ORIGINS=https://your-frontend.example`
   - `MAX_IMAGE_UPLOAD_MB=10`
   - `MAX_PDF_UPLOAD_MB=20`
4. Deploy and verify `GET https://your-backend.onrender.com/health`.
5. Check Render logs for missing artifacts or startup errors.

To later enable local currency loading, set `CURRENCY_MODEL_ENABLED=true` and `CURRENCY_MODEL_WEIGHTS=app/currency_detection/artifacts/currency_model.weights.h5`. Use an instance with more memory than 512 MB.

## Frontend deployment

Set this in the frontend hosting platform:

```text
VITE_API_BASE_URL=https://your-backend.onrender.com
```

Build:

```bash
cd frontend
npm ci
npm run build
```

Set the corresponding origin in Render `CORS_ORIGINS`.

## Verification

Passed:

- Python source compilation
- 12 Python tests
- Frontend production build
- FastAPI application import
- `/health` route registration
- Currency upload route validation
- Existing fraud route code import
- Docker backend image build
- Docker container startup and `GET /health` smoke test

Not fully passed or not run:

- TensorFlow currency checkpoint load/prediction on this host because TensorFlow/Python 3.11 is not installed in the current host environment.
- Docker build/container health check while Docker build is completing.
- Live Render deployment test.
- Hosted frontend/backend CORS test.

## Remaining limitation

The trained currency weights need a verified load-and-prediction run under TensorFlow 2.20/Keras 3.12 and Python 3.11 before claiming currency deployment is fully verified. The architecture is reconstructed by `CurrencyDetectionModel`; a weights mismatch or axes mismatch must be resolved at that stage rather than silently accepting random weights.
