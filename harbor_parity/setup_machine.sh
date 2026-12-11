#!/bin/bash
# Prepare one machine for the original side of the Harbor parity runs. Run as root in a
# container of EvoEval's own evaluation image:
#   evoeval/evoeval@sha256:47479ef7f0cc830659c99cae75cd03ba898773ca4643d54f27995bbd8d25dc7c
# (Python 3.9.17, evoeval 0.1.0, evalplus 0.2.0), with this repository at $REPO.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)

# Debian 10 (buster) packages moved to archive.debian.org.
sed -i -e 's|http://deb.debian.org/debian-security|http://archive.debian.org/debian-security|g' \
       -e 's|http://security.debian.org/debian-security|http://archive.debian.org/debian-security|g' \
       -e 's|http://deb.debian.org/debian|http://archive.debian.org/debian|g' \
       -e '/buster-updates/d' /etc/apt/sources.list
echo 'Acquire::Check-Valid-Until "false";' > /etc/apt/apt.conf.d/99archive
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl ca-certificates build-essential git

# Packages that codegen/model.py imports at module load (codegen has no requirements file),
# at versions of March 2024 (the v0.1.0 release) that import on Python 3.9. numpy stays at
# the image's 1.26.4, so the evaluator's environment is unchanged.
pip install --no-cache-dir "numpy==1.26.4" "vllm==0.3.3" "transformers==4.38.2" \
    "anthropic==0.21.3" "openai==1.14.3" "google-generativeai==0.4.1" "tiktoken==0.6.0" "rich==13.7.1" "httpx==0.27.0"
python3 -c "import numpy, evalplus; assert numpy.__version__ == '1.26.4', numpy.__version__"

# Agents run as non-root users (codegen/model.py creates one per problem; the agent
# program is installed for the user `agent`). They must not see EvoEval: its data cache and
# this repository are in root's home, and the installed evoeval/evalplus packages and the
# image's repository copy are removed from the system (the Harbor task image does the same).
# The original runs with this repository's `evoeval` and a root-only copy of evalplus 0.2.0.
id agent >/dev/null 2>&1 || useradd -m -u 1000 -s /bin/bash agent
SP=/usr/local/lib/python3.9/site-packages
mkdir -p /root/pylib
cp -a "$SP/evalplus" "$SP/evalplus-0.2.0.dist-info" /root/pylib/
pip uninstall -y -q evoeval evalplus
rm -rf /evoeval
chmod 700 /root

# mini-swe-agent, installed as Harbor installs it (uv tool, Python 3.12).
runuser -u agent -- bash -lc '
set -euo pipefail
if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
if [ -f "$HOME/.local/bin/env" ]; then source "$HOME/.local/bin/env"; fi
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv tool install --python 3.12 mini-swe-agent==2.4.6 --with "litellm[mcp]" --with orjson --with fastapi
mini-swe-agent --help >/dev/null
'

# Download the EvoEval data once (into root's cache).
cd "$REPO" && PYTHONPATH="$REPO:/root/pylib" python3 -c "from evoeval.data import get_evo_eval; print(len(get_evo_eval('EvoEval_difficult')))"
