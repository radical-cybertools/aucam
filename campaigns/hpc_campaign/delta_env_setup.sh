#!/bin/bash
# Create and configure the hpc_campaign VE on Delta HPC.
#
# Run once to create the VE:
#   export WORK_DIR=<your_work_dir>
#   bash campaigns/hpc_campaign/delta_env_setup.sh
#
# Sourced by delta_sbatch.sh to set VE.
# Override VE by exporting it before calling this script.

: "${WORK_DIR:?WORK_DIR must be set}"

VE="${VE:-${WORK_DIR}/ve/demo_aucam}"
export VE

echo "VE : ${VE}"

# VE creation only runs when this script is executed directly, not when sourced.
# delta_sbatch.sh sources this file only to get the path variables above.
[[ "${BASH_SOURCE[0]}" != "${0}" ]] && return 0

if [ -d "${VE}" ]; then
    echo "VE already exists — skipping creation."
    exit 0
fi

CM_DIR="${CM_DIR:-${WORK_DIR}/campaign_manager}"
RADEX_REPO="${RADEX_REPO:-${WORK_DIR}/radex}"

echo ""
echo "Creating VE at ${VE} ..."
module load python/3.13.5-gcc13.3.1
python3 -m venv --copies "${VE}"
source "${VE}/bin/activate"

pip install --upgrade pip --quiet
pip install --quiet -e "${CM_DIR}[dragon,telemetry]"

# ── Build radex against THIS VE's Dragon ──────────────────────────────────────
# Order matters.  radex's C++ core links against libdragon, and the Dragon that
# counts is the one pip has just put in this VE -- not whatever happens to be on
# the system.  Built before the VE exists, as it was, libradex.so comes out
# needing symbols the loaded Dragon does not have, and the campaign dies on its
# first data-backend call with an undefined dragon::... symbol.
DRAGON_BASE_DIR="$(python -c 'import dragon, os; print(os.path.dirname(dragon.__file__))')"
DRAGON_INCLUDE_DIR="${DRAGON_BASE_DIR}/include"
DRAGON_LIB_DIR="${DRAGON_BASE_DIR}/lib"
DRAGON_VERSION="$(python -c 'import dragon; print(dragon.__version__)')"
# DRAGON_BASE_DIR is how radex's cmake finds Dragon (cmake/radex-backends.cmake
# hints on it, else it falls back to dragon-config); the other two are what
# radex's python setup.py requires when the core has Dragon support.
export DRAGON_BASE_DIR DRAGON_INCLUDE_DIR DRAGON_LIB_DIR

if [ ! -d "${RADEX_REPO}" ]; then
    echo "Cloning radex into ${RADEX_REPO} ..."
    git clone https://github.com/radical-cybertools/radex.git "${RADEX_REPO}"
fi

# The stamp records the Dragon the core was built against, so a Dragon upgrade
# in the VE rebuilds it.  The old guard was "any .so on disk", which kept a
# stale core forever.
# lib64 on Delta, lib elsewhere -- radex's own setup.py globs lib* too.
RADEX_LIB="$(ls "${RADEX_REPO}"/install/lib*/libradex.so 2>/dev/null | head -1)"
RADEX_STAMP="${RADEX_REPO}/install/.dragon-version"
if [ -n "${RADEX_LIB}" ] && [ "$(cat "${RADEX_STAMP}" 2>/dev/null)" = "${DRAGON_VERSION}" ]; then
    echo "radex already built against dragon ${DRAGON_VERSION} — skipping cmake."
else
    echo "Building radex (cmake) against dragon ${DRAGON_VERSION} ..."
    rm -rf "${RADEX_REPO}/build"   # a cached CMake config still points at the old Dragon
    # Dragon only: BUILD_SMARTREDIS defaults ON and wants smartredisConfig.cmake,
    # which Delta has not got -- and AuCaM reaches Redis through Rhapsody, never
    # through radex.  Tests and examples are not ours to build either.
    #
    # ENABLE_PYTHON=OFF: that block runs find_package(Python3), and Delta's
    # system CMake is older than python 3.13, so it rejects the VE's
    # interpreter as the "wrong version".  It would pip-install the client
    # non-editable anyway; the editable install below is the one we want, and
    # the headers it needs (build_config.hpp) come with the C++ install.
    cmake -S "${RADEX_REPO}" -B "${RADEX_REPO}/build" \
          -DCMAKE_INSTALL_PREFIX="${RADEX_REPO}/install" \
          -DBUILD_DRAGON=ON \
          -DBUILD_SMARTREDIS=OFF \
          -DBUILD_TESTS=OFF \
          -DBUILD_EXAMPLES=OFF \
          -DENABLE_PYTHON=OFF || {
        echo "radex cmake configure failed — nothing was installed." >&2
        exit 1
    }
    cmake --build "${RADEX_REPO}/build" --target install || {
        echo "radex build failed — nothing was installed." >&2
        exit 1
    }
    # Only now: a stamp written after a failed build would skip the next rebuild.
    echo "${DRAGON_VERSION}" > "${RADEX_STAMP}"
fi

pip install --quiet -e "${RADEX_REPO}/src/python" || {
    echo "radex's python client failed to build against ${RADEX_REPO}/install." >&2
    exit 1
}

# ── Prove the core loads, here and not inside a campaign ──────────────────────
export LD_LIBRARY_PATH="${RADEX_REPO}/install/lib64:${RADEX_REPO}/install/lib:${DRAGON_LIB_DIR}:${LD_LIBRARY_PATH:-}"
if ! python -c 'from radex.clients.core import DragonClient'; then
    echo "" >&2
    echo "radex's client does not load against dragon ${DRAGON_VERSION}." >&2
    echo "An undefined dragon::... symbol means the core and Dragon disagree:" >&2
    echo "  rm -rf ${RADEX_REPO}/build ${RADEX_REPO}/install, then rerun this script" >&2
    exit 1
fi

echo ""
echo "=== VE ready ==="
echo "Python    : $(python --version)"
echo "asyncflow : $(python -c 'import radical.asyncflow; print(radical.asyncflow.__version__)')"
echo "rhapsody  : $(python -c 'import rhapsody; print(rhapsody.__version__)')"
echo "dragon    : $(python -c 'import dragon; print(dragon.__version__)')"
echo "radex     : $(python -c 'import radex; print(getattr(radex, "__version__", "installed"))')"
