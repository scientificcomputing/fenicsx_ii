# Releasing

Versions are managed with [bump-my-version](https://callowayproject.github.io/bump-my-version/), configured in `pyproject.toml` and installed with the `dev` dependencies.
Between releases the version is a development version, `X.Y.Z.dev0`; a release drops the suffix.
Each bump makes a commit but no tag, so start from a clean working tree. `bump-my-version show-bump` previews what each bump gives.

1. On a branch, run `bump-my-version bump release` (`0.10.0.dev0 -> 0.10.0`), open a pull request and merge it once the tests pass.
2. Tag the merged commit on `main`. Pushing the tag publishes the documentation, and the package to PyPI, where a version can't be uploaded twice. It is only published if the tag matches the version in `pyproject.toml`:

   ```bash
   git switch main && git pull
   git tag v0.10.0
   git push origin v0.10.0
   ```

3. In a new pull request, start the next version with `bump-my-version bump minor` (`0.10.0 -> 0.11.0.dev0`).

For a patch release, use `bump patch` (`0.10.0 -> 0.10.1.dev0`) in step 3, and then start again from step 1.

## Documentation

The [web page](https://scientificcomputing.github.io/fenicsx_ii/) has the documentation of `main`, of the newest release as `stable`, and of each older minor release from the one set in `.github/docs-versions.toml`. A version is only published if its tests pass and every demo runs.

Releasing a new minor version adds it to `.github/docs-versions.toml`, with the DOLFINx image of the previous one. Change that image in the pull request of the release if a newer DOLFINx release is out.

The built HTML is kept in the `docs-archive` release, which must not be deleted. A release that fails to build gets a `docs-vX.Y.Z-<commit>.failed` mark there, and isn't built again until the mark is deleted.

## Supported DOLFINx versions

The version of `fenicsx_ii` is independent of that of DOLFINx. The oldest supported DOLFINx is set by hand, in two places to keep in sync: `fenics-dolfinx>=0.10.0` in `pyproject.toml`, and the oldest image in `.github/workflows/tests.yml`.
