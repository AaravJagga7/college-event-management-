#!/usr/bin/env bash
# Queue a build of rvce-mlops-pipeline (used by the git post-commit hook and the file watcher).
# If the Jenkinsfile changed since the last trigger, reload Jenkins configuration first so the job uses it.
set -uo pipefail
cd "$(dirname "$0")/../.."
[ -f infra/jenkins/.env ] || exit 0
set -a; . infra/jenkins/.env; set +a
URL=http://127.0.0.1:8094; AUTH="admin:${JENKINS_ADMIN_PASSWORD}"; JAR=$(mktemp)
curl -sf -o /dev/null "${URL}/login" || exit 0          # Jenkins not running: nothing to do
CRUMB=$(curl -sf -c "${JAR}" -u "${AUTH}" "${URL}/crumbIssuer/api/json" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['crumbRequestField']+':'+d['crumb'])")
STAMP="${AGENT_WORKDIR}/.jenkinsfile.mtime"
MTIME=$(stat -f %m Jenkinsfile)
if [ "$(cat "${STAMP}" 2>/dev/null)" != "${MTIME}" ]; then
  curl -sf -b "${JAR}" -u "${AUTH}" -H "${CRUMB}" -X POST "${URL}/configuration-as-code/reload" -o /dev/null \
    && echo "${MTIME}" > "${STAMP}" && echo "Jenkins configuration reloaded (Jenkinsfile changed)"
fi
curl -sf -b "${JAR}" -u "${AUTH}" -H "${CRUMB}" -X POST "${URL}/job/rvce-mlops-pipeline/build?cause=${1:-trigger}" -o /dev/null \
  && echo "Jenkins build queued (${1:-trigger})"
rm -f "${JAR}"
