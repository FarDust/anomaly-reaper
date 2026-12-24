# Changelog

## 0.2.0

- Require Python 3.12 or newer and pin 3.13. See `docs/adr/python_313_dependencies_adr.md`.
- Update all dependencies, among them numpy 2.x, pandas 3.x, scikit-learn 1.10, SQLAlchemy 2.1 and LangChain 1.x.
- Keep `postgresql://` URLs working with SQLAlchemy 2.1.
- Install the Docker image from the lockfile.
- Keep `mcp` below 2: `fastapi-mcp` 0.4.0, the newest, fails with version 2.
