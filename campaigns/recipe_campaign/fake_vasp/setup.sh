# Run "source fake_vasp/setup.sh" from the main folder to use the pretend VASP.
export PATH="$PWD/fake_vasp:$PATH"                     # so that "vasp_std" means the pretend one
export QUACC_VASP_PP_PATH="$PWD/fake_vasp/potentials"  # placeholder pseudopotential files
export QUACC_RESULTS_DIR="$PWD/results"                # where quacc keeps each run's folder
export QUACC_VASP_USE_CUSTODIAN=False                  # Custodian needs real pseudopotentials
mkdir -p results
