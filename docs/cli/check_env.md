# vllm check-env

`vllm check-env --gr` checks the installed vLLM version and reports the
selected platform. On Ascend it also checks the vendor runtime packages.

## Usage

```bash
vllm check-env --gr          # Validate the selected platform
vllm check-env --gr --npu    # Require the Ascend NPU platform
```

## What it checks

The command runs the environment check supplied by the selected GR platform.
`--npu` additionally requires an Ascend native platform, including when an
installed GR plugin handles it. Both platforms require vLLM 0.34.0. The
[Ascend guide](../getting_started/installation/npu.md) documents the vendor packages.

The Triton check imports the module that Python actually resolves. Installing
the `triton-ascend` distribution is not sufficient on its own: a standard
`triton` wheel installs the same top-level package and can overwrite it.

On Atlas A2 the command checks the version of `flash-linear-attention-npu-a2`
and loads the three GDN operators that vLLM-Ascend imports from
`fla_npu.ops.ascendc`. It reports the installed wheel version and
`fla_npu.ops.ascendc: available` when those imports succeed.

## Output and exit status

On success the command prints a header followed by one `name: value` line per
validated item:

```text
vLLM-GR environment check passed
  vllm: 0.34.0
  platform: cuda
```

A version mismatch or a missing or broken Ascend runtime raises an error with
the found and required versions, and the command exits non-zero. `--npu` on a
host whose auto-detection selects another device fails the platform check.

## Scope

The check covers the runtime pair for the selected platform only. Unselected
vendor runtimes are not validated, and the command does not import the serving
command's optional dependencies, such as the gRPC extra.

For the package contract behind these versions, see
[installation](../getting_started/installation/README.md) and
[dependency policy](../contributing/dependency_policy.md).
