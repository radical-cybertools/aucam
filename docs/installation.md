# Installation

AuCaM needs Python 3.11 or newer.

```bash
pip install aucam
python -c "import aucam; print(aucam.__version__)"    # check it
```

## Optional features

| Extra | Adds |
|---|---|
| `aucam[redis]` | Redis data backend, and `aucam-report` over Redis |
| `aucam[dragon]` | Dragon execution and data backend for multi-node HPC runs |
| `aucam[telemetry]` | AsyncFlow / RHAPSODY telemetry |
| `aucam[plotting]` | matplotlib, for the example figures |

The Redis backend also needs a `redis-server` program on the `PATH`.

The ADR controller and scheduling policy need radical.adr, which is not on PyPI
yet:

```bash
pip install git+https://github.com/radical-cybertools/radical.adr.git
```

## Development

```bash
git clone https://github.com/radical-cybertools/aucam
cd aucam
pip install -e ".[redis,dev,docs]"
pytest
mkdocs serve    # this site, at http://127.0.0.1:8000
```
