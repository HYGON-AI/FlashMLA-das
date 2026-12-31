#!/usr/bin/env bash
set -eo pipefail
: "${PYPI_URL:?}" "${AICC_INSTALLER_URL:?}" "${TORCH_VERSION:?}" "${TRITON_VERSION:?}"
for url in "$PYPI_URL" "$AICC_INSTALLER_URL"; do
  host=${url#*://}
  echo "::add-mask::${host%%:*}"
  echo "::add-mask::$url"
done
# Keep Git configuration and package caches writable inside the ARC container.
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
  HOME=$(mktemp -d)
  export HOME
fi
git config --global --add safe.directory "$PWD"
if [[ "$(git rev-parse --abbrev-ref HEAD)" == HEAD ]]; then
  git checkout -b ci-flashmla
fi
curl -fsSL --retry 3 "$AICC_INSTALLER_URL" -o /tmp/hcu_llvm_installer.sh
bash /tmp/hcu_llvm_installer.sh --major 2.0.0 --dtk-dir /opt/dtk
# shellcheck source=/dev/null
source /opt/dtk/env.sh
set -u
export ROCM_HOME=/opt/dtk
export PIP_TRUSTED_HOST
PIP_TRUSTED_HOST="$(python -c 'import os, urllib.parse; print(urllib.parse.urlsplit(os.environ["PYPI_URL"]).hostname)')"
export PIP_INDEX_URL="${PYPI_URL%/}/nightly/dtk2610/+simple"
das_index="${PYPI_URL%/}/das_nightly/dtk2610/+simple"
python -c 'import sys; assert sys.version_info[:2] == (3, 12)'
python -m pip install packaging
if [[ $1 == build ]]; then
  python ci_script/nightly.py "$das_index" "$TORCH_VERSION" "$TRITON_VERSION" > nightly.txt
fi
cat nightly.txt
export PIP_CONSTRAINT
PIP_CONSTRAINT="$(mktemp)"
cat nightly.txt > "$PIP_CONSTRAINT"
printf 'numpy==1.26.2\npandas==2.2.3\n' >> "$PIP_CONSTRAINT"
python -m pip install --extra-index-url "$das_index" -r nightly.txt numpy pandas
python -c 'import torch, triton; assert torch.version.hip; print(torch.__version__, triton.__version__)'

if [[ $1 == build ]]; then
  bash ci_script/build_wheel_and_manylinux.sh
  exit 0
fi
python -m pip install --upgrade --force-reinstall --no-cache-dir --only-binary=optest \
  -i "${PYPI_URL%/}/open/deps/+simple/" --no-deps optest
optest_version=$(python -c 'from importlib.metadata import version; print(version("optest"))')
python -m pip install "optest==$optest_version" rich
python -m pip install --force-reinstall --no-deps dist/*manylinux*.whl
cd /tmp
python -c 'import torch, flash_mla; assert torch.cuda.device_count() == 1; print(torch.cuda.get_device_name(0), flash_mla.__file__)'
cd "$OLDPWD"
rc=0
optest --op_name flashmla --test_mode all --test_dir "$PWD" --gpus 0 2>&1 | tee optest.log || rc=$?
run=$(sed -nE 's|^[[:space:]]*output=(/op_test_output/flashmla/[a-zA-Z0-9_.-]+)[[:space:]]*$|\1|p' optest.log | tail -1)
if [[ -z "$run" || ! -f "$run/.optest-results.json" ]]; then
  echo 'Missing optest results' >&2
  exit 1
fi
python ci_script/flashmla_report.py "$run" reports "$rc"
exit "$rc"
