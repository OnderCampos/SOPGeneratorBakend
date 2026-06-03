# SOP Generator Standalone API

Standalone FastAPI service that keeps the current SOP generation behavior without Azure Functions.

## What Changed

- This project is a separate backend under `APIStandalone/`.
- Azure Functions hosting was removed.
- The API now supports split-stage generation:
  1. `POST /api/v1/sops/analyze`
  2. `POST /api/v1/sops/document`
- `POST /api/v1/sops/generate` remains available as a compatibility endpoint that runs both stages in one request.

## Endpoint

### `POST /api/v1/sops/analyze`

Accepts `multipart/form-data` with:

- `file`: optional `.pdf`, `.docx`, or `.doc`
- `description`: optional text

At least one of `file` or `description` is required.

Returns JSON with:

- `analysis`
- `token_usage`

This endpoint performs the chunked analysis flow:

1. parse the uploaded file and/or description
2. split extracted text into chunks
3. analyze each chunk independently with the analysis agents
4. consolidate chunk analyses into the final `SopAnalysis`

### `POST /api/v1/sops/document`

Accepts a JSON body matching the `analysis` payload returned by `/api/v1/sops/analyze`.

Default response:

- streamed `.docx` file

Optional query:

- `response_format=json`

JSON response fields:

- `filename`
- `media_type`
- `content_base64`
- `token_usage`
- `analysis`

This endpoint uses the precomputed analysis to:

1. generate the SOP content
2. build the `.docx`
3. return the document

### `POST /api/v1/sops/generate`

Accepts `multipart/form-data` with:

- `file`: optional `.pdf`, `.docx`, or `.doc`
- `description`: optional text

At least one of `file` or `description` is required.

Default response:

- streamed `.docx` file

Optional query:

- `response_format=json`

JSON response fields:

- `filename`
- `media_type`
- `content_base64`
- `token_usage`
- `analysis`

Token usage headers are preserved:

- `X-AI-Input-Tokens`
- `X-AI-Output-Tokens`
- `X-AI-Total-Tokens`
- `X-AI-Call-Count`

This endpoint remains the compatibility wrapper that executes:

1. parse input
2. analyze input
3. generate SOP content
4. build the `.docx`

## Run Locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Set the environment variables in `.env`.

Required:

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_DEPLOYMENT`
- `API_VERSION`

Optional:

- `LOGGING_ENDPOINT`
- `LLMOPS_API_KEY`
- `LLMOPS_EMAIL`
- `CORS_ALLOWED_ORIGINS`
- `SOP_TEMPLATE_PATH`
- `DEBUG_SWARM`
- `MAX_UPLOAD_SIZE_MB`
- `ALLOW_LEGACY_DOC`
- `ANALYSIS_CHUNK_MAX_CHARS`
- `ANALYSIS_CHUNK_OVERLAP_CHARS`
- `SOP_GENERATION_TIMEOUT_SECONDS`
- `SOP_ANALYSIS_TIMEOUT_SECONDS`
- `SOP_DOCUMENT_TIMEOUT_SECONDS`
- `AZURE_OPENAI_TIMEOUT_SECONDS`
- `LEGACY_DOC_CONVERSION_TIMEOUT_SECONDS`

`CORS_ALLOWED_ORIGINS` accepts a comma-separated list of origins. By default the app allows:

- `http://localhost:5173`
- `http://127.0.0.1:5173`
- `https://happy-bay-00652b30f.7.azurestaticapps.net`

3. Start the server:

```bash
uvicorn app.main:app --reload
```

## Notes

- `SOP_ANALYSIS_TIMEOUT_SECONDS` controls `/analyze` and the analysis stage of `/generate`.
- `ANALYSIS_CHUNK_MAX_CHARS` controls the target size of each analysis chunk.
- `ANALYSIS_CHUNK_OVERLAP_CHARS` controls how much trailing context is repeated into the next chunk.
- `SOP_DOCUMENT_TIMEOUT_SECONDS` controls `/document` and the SOP-writing stage of `/generate`.
- `SOP_GENERATION_TIMEOUT_SECONDS=0` disables the app-level analysis and document timeouts unless a stage-specific timeout overrides them.
- `SOP_ANALYSIS_TIMEOUT_SECONDS=0` disables only the analysis-stage timeout.
- `SOP_DOCUMENT_TIMEOUT_SECONDS=0` disables only the document-generation timeout.
- `AZURE_OPENAI_TIMEOUT_SECONDS=0` leaves the Azure OpenAI client without an explicit request timeout.
- `LEGACY_DOC_CONVERSION_TIMEOUT_SECONDS=0` removes the LibreOffice `.doc` conversion timeout.
- If the stage-specific timeout variables are not set, the app falls back to `SOP_GENERATION_TIMEOUT_SECONDS`.
- Legacy `.doc` parsing is disabled by default and still depends on LibreOffice `soffice`.
- Removing these app-level timeouts does not bypass limits imposed by the browser, reverse proxy, container ingress, or hosting platform.
- The recommended browser flow is `/analyze` first, then `/document`, instead of holding the entire pipeline open in one HTTP request.
