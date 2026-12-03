# GitHub Branching & CI/CD Documentation

## 1. Recommended Git Branching Model
- `main`: Production-ready releases; triggers `docker-build.yml` on push.
- `develop`: Integration branch for tested feature branches.
- Feature branches (merge into `develop` via Pull Request):
  - `feature/data-processing`
  - `feature/ml-model`
  - `feature/mlops`
  - `feature/frontend`
  - `feature/devops`

### Example Branch Creation (PowerShell)
```powershell
git checkout -b develop
git checkout -b feature/data-processing
```

---

## 2. Workflows Overview
1. **CI Pipeline (`.github/workflows/ci.yml`):**
   - Triggers on `push` (`main`, `develop`, `feature/**`) and `pull_request` (`main`, `develop`).
   - Runs syntax compilation (`python -m compileall`), static checks (`ruff`), the full `pytest -v` test suite, and a `docker build` verification.
2. **Docker Build & Publish (`.github/workflows/docker-build.yml`):**
   - Triggers on pushes to `main` or manual `workflow_dispatch`.
   - Runs `pytest -v`, builds the Docker image, and optionally pushes to Docker Hub **only** if `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` are configured in **GitHub Repository → Settings → Secrets and variables → Actions**.

---

## 3. Pinned GitHub Actions & Upgrade Guide

| Action | Pinned Version | Purpose |
| :--- | :--- | :--- |
| `actions/checkout` | `@v4` | Repository checkout |
| `actions/setup-python` | `@v5` | Python 3.11 setup and pip caching |
| `docker/setup-buildx-action` | `@v3` | Docker Buildx setup |
| `docker/login-action` | `@v3` | Optional Docker Hub authentication |
| `docker/build-push-action` | `@v6` | Docker image build and optional push |

To upgrade actions safely:
1. Review release notes on each action's official GitHub repository for breaking changes.
2. Update the major/minor tag (or full commit SHA) in `.github/workflows/ci.yml` and `.github/workflows/docker-build.yml` on a feature branch.
3. Open a Pull Request and verify the `CI Pipeline` passes before merging.
