# Installation

AuCaM needs Python 3.11 or newer.

```bash
pip install aucam
pip show aucam    # check the version
```

## Optional features

Install them by name, for example `pip install "aucam[redis]"`:

| Extra | Adds |
|---|---|
| `aucam[redis]` | Reports through Redis, for runs on several nodes |
| `aucam[dragon]` | Tasks and reports through Dragon, for large HPC runs |
| `aucam[telemetry]` | Telemetry from AsyncFlow and RHAPSODY, with GPU use on NVIDIA nodes |
| `aucam[plotting]` | matplotlib, for the example figures |

The Redis backend also needs a `redis-server` program on the `PATH`.

The ADR controller and scheduling policy need radical.adr. Install it from GitHub:

```bash
pip install git+https://github.com/radical-cybertools/radical.adr.git
```

## Development

```bash
git clone https://github.com/radical-cybertools/aucam
cd aucam
pip install -e ".[redis,dev,docs]"
pytest
mkdocs serve    # this site, at http://127.0.0.1:8000/aucam/
```
