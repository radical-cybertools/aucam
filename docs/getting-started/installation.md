# Installation

AuCaM needs Python 3.11 or newer.

```bash
python3 -m venv venv
source venv/bin/activate
pip install aucam
```

Check the installation:

```bash
python -c "import aucam; print(aucam.__version__)"
```

## Optional features

| Feature | Command |
|---|---|
| Reports through Redis, for command-line workflows | `pip install "aucam[redis]"` |
| Dragon backend, for multi-node runs | `pip install "aucam[dragon]"` |
| Telemetry export (OpenTelemetry, GPU metrics) | `pip install "aucam[telemetry]"` |
| Plots of the example campaigns | `pip install "aucam[plotting]"` |

The Redis feature also needs a `redis-server` program on the `PATH`. The Dragon
feature needs a Python version that Dragon supports, currently 3.11 to 3.13.

`ADRController` and `ADRSchedulingPolicy` need radical.adr, which is not on
PyPI:

```bash
pip install git+https://github.com/radical-cybertools/radical.adr.git
```

## Install from source

The example campaigns are in the repository, not in the PyPI package:

```bash
git clone https://github.com/radical-cybertools/aucam.git
cd aucam
pip install .
```

Next: the [quick start](quick-start.md).
