#!/bin/bash
# Job entry point. This iteration: hardening audit (reference rebuild at
# OPT-1.3B, variants, shortcuts, analysis). See hardening/job.sh.
set -uo pipefail
cd /home/user
bash hardening/job.sh
