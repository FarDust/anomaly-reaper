# Python 3.13 and current libraries

Status: accepted, 2026-12-23

## Context

The project ran on Python 3.10 with libraries from early 2025. Projects should run on Python 3.12 or newer and share library versions, so that uv can share the installed files between them.

## Decision

- Pin Python 3.13; allow 3.12.
- Raise every dependency to its current release, except `mcp`, which stays below 2: `fastapi-mcp` 0.4.0, the newest, fails with version 2.
- Name `psycopg2` in PostgreSQL URLs that name no driver (`src/anomaly_reaper/config.py`). SQLAlchemy 2.1 reads `postgresql://` as psycopg 3, which is not installed, and `docker-compose.yml` uses that form.
- Remove the `vertexai` package. `google-cloud-aiplatform` provides the module.
- The Docker image installs from `uv.lock`.

## Alternatives

- Move to psycopg 3: a larger change that needs a test against a real database.
- Stay on SQLAlchemy 2.0: it only delays the same change.

## Consequences

- Scalers saved with scikit-learn 1.6 still load, with a version warning.
- `vertexai.vision_models` still exists in `google-cloud-aiplatform` 2.13.0, but Google lists it as removed. It needs a replacement.

## Verification

The test suite has the same 10 failures and 2 errors before and after; three new cases cover the driver. The saved PCA model gives the same results. Not run: Docker build, PostgreSQL and Google Cloud.
