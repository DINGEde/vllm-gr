# Ascend installation

This checkout targets vLLM 0.34.0 with the official vLLM-Ascend 0.34.0rc1
plugin on Atlas A2 (910B). Use Linux ARM64, an A2-compatible host driver,
and the vendor Python 3.12 environment. The release pairs CANN
9.3.0_20261128161700 with PyTorch 2.10.0, TorchNPU 2.10.0.post7 and
Triton-Ascend 3.6.0.post2. The vendor Dockerfile installs the A2 FLA package
(`flash-linear-attention-npu-a2==26.11.0.dev20261126`, import `fla_npu`) from
the Ascend nightly wheel index. See the
[official release notes](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.34.0rc1).

## Build the A2 image

The CI build uses the vendor's
[Ubuntu A2 Dockerfile at the release commit](https://github.com/vllm-project/vllm-ascend/blob/f76408ca5744871adfe43a15a31a458d973b45fd/Dockerfile).
Run Buildx Bake from the GR checkout with a Linux ARM64 builder.

```bash
docker buildx bake -f docker/npu-ci.hcl --load --set npu.tags=vllm-gr:ascend-0.34.0rc1 npu
```

This builds the official A2 environment from its pinned tag and commit, then
installs the matching xllm-ops and GR. The build verifies the vLLM and
vLLM-Ascend source revisions and package versions. Start this image using the
[vendor A2 container instructions](https://github.com/vllm-project/vllm-ascend/blob/v0.34.0rc1/docs/source/getting_started/quick_start/ascend_image/atlas-a2.inc.md)
with the devices assigned to your job. In this image GR is installed in
`/opt/vllm-gr`. Continue with [runtime verification](#verify-the-runtime).

## Install in an existing vendor environment

For development in a separately built official RC environment, first check
that `npu-smi info` reports the assigned 910B device, then follow the steps
below from the GR checkout. Use the same CANN build as the vendor runtime
when building custom operators.

### Install xllm-ops

From the GR checkout, run the installer with the Python environment that will
run vLLM. It builds the six A2 kernels and the `custom_ops` wheel from
`d5694d2248e24902b5a6331aa909b283a38f5bd6` using the same binding build
as the CI image. Force a rebuild when preparing the environment because
earlier builds also use the package name and version `custom_ops==1.0`.
The installer imports the binding and checks that it exports all six functions.

```bash
source "${ASCEND_TOOLKIT_HOME}/set_env.sh"
XLLM_OPS_FORCE_REBUILD=1 bash tools/npu/install_xllm_ops.sh
source tools/npu/xllm_env.sh
load_xllm_env
```

### Install vLLM-GR

=== "Standard"

    ```bash
    VLLM_GR_TARGET_DEVICE=npu python -m pip install -e . --no-build-isolation
    ```

=== "Development"

    ```bash
    VLLM_GR_TARGET_DEVICE=npu python -m pip install -e ".[dev]" --no-build-isolation
    ```

The vendor runtime comes from the container. Verify the installed packages
in its Python environment.

```bash
python -c 'from importlib.metadata import version; print("vllm", version("vllm")); print("vllm-ascend", version("vllm-ascend")); print("vllm-gr", version("vllm-gr"))'
```

### Verify the runtime

In the same shell with the CANN and custom operator environment loaded, check
the platform, NumPy/OpenCV import and the three fused Beam execution operators.

```bash
python -m vllm_gr.entrypoints.cli.main check-env --gr --npu
python -c "import numpy, cv2; print('numpy', numpy.__version__, 'cv2', cv2.__version__)"
python - <<'PYOPS'
import torch_npu
from vllm_gr.ops.npu import beam_ops

if not beam_ops.is_available():
    raise SystemExit(beam_ops.unavailable_reason())
print("Beam execution operators available")
PYOPS
```

The environment report should show `platform: npu`, the A2 FLA wheel
version and `fla_npu.ops.ascendc: available`. The operator probe checks
that the binding exports `cache_unshared_kv`, `x_attention` and
`select_unshared_kv`. The quickstart below exercises inference on the device.

To use `vllm ... --gr` commands, apply the
[vLLM 0.34.0 CLI dispatch patch](../../cli/README.md#command-form-and-installation).
The vendor image installs vLLM in editable mode. Use the source root reported
by `python -m pip show vllm` as the patch target.

## Quick start

- [Run OneRec offline](../quickstart.md#ascend) to generate candidates on the NPU.
- [Serve OneRec over HTTP](../quickstart.md#online-serving) to check returned SIDs against a catalog.
- [Beam search on Ascend](../../user_guide/beam_search_npu.md) covers full-vocabulary generation. [Decode execution modes](../../design/feature/npu_decode_execution.md) describes xllm and cascade attention.

## Optional XAttention output binding

For direct writes to the caller's attention buffer, follow the
[optional extension build and verification steps](../../user_guide/beam_search_npu.md#optional-xattention-output-binding).

## Dependency checking on Ascend

For local validation, see the
[Ascend test runtime](../../contributing/ci/local_runner.md#ascend-test-runtime).
For the environment check's output and exit status, see [check-env](../../cli/check_env.md).

Run `python -m pip check` and record the package versions with the device
results. GR uses NumPy 2.2.6 with the vendor OpenCV wheel. On Python 3.12,
OpenCV requires NumPy 2 or later, while Triton-Ascend 3.6.0.post2 declares
`numpy==1.26.4`. Record this conflict and exercise the active NumPy, cv2 and
Ascend Triton imports. Keep the vendor Triton namespace: a standard Triton
wheel can replace its Ascend backend. The runtime check imports
`triton._C.libtriton.ascend` to catch that replacement.
