# One campaign for 11 quacc recipes

python3 -m venv .venv && source .venv/bin/activate      # Python 3.11 or newer
pip install "git+https://github.com/radical-project/campaign_manager"   # AuCaM itself
pip install pyyaml "quacc[atomate2,fairchem]"
source fake_vasp/setup.sh                               # the pretend VASP; no physics
python run_campaign.py                                  # the recipe in campaign.yaml
python run_campaign.py matpes                           # another recipe, nothing else changed

Take AuCaM from GitHub as above. `pip install aucam` gives an older version that this code does not work with.

Read the files in this order: campaign.yaml, catalog.yaml, runner.py, controller.py, run_campaign.py.
With the pretend VASP, every label has the same made-up-for-testing energy. Never use those labels.
