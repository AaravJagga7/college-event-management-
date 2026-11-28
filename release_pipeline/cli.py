"""
Command line for the release gates and deployment (used by GitHub Actions and by people).

  python -m release_pipeline.cli lint | test | quality | trivy-source
  python -m release_pipeline.cli build [--tag T] | trivy-image REF | push REF [--registry R]
  python -m release_pipeline.cli registry-up | vault-up
  python -m release_pipeline.cli pending | approve ID --approver N --reason R | reject ID ...
  python -m release_pipeline.cli status | rollback ENV --reason R
"""

import argparse
import json
import sys
import time

from release_pipeline import approval, checks, deploy, vault
from release_pipeline.common import GateFailed, git_sha, load_config, run

REGISTRY_IMAGE = "registry:3.1.2"


def registry_up() -> dict:
    state = run(["docker", "ps", "-a", "--filter", "name=^rvce-registry$", "--format", "{{.State}}"]).stdout.strip()
    if not state:
        run(["docker", "run", "-d", "--name", "rvce-registry", "--restart", "unless-stopped", "-p", "127.0.0.1:5001:5000",
             "-v", "rvce-registry:/var/lib/registry", REGISTRY_IMAGE])
    elif state != "running":
        run(["docker", "start", "rvce-registry"])
    return {"registry": load_config()["registry"]["local"]}


def vault_up() -> dict:
    vault.start_server()
    client = vault.Vault()
    for _ in range(30):
        if client.healthy():
            return vault.setup()
        time.sleep(1)
    raise GateFailed("Vault did not become healthy")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="release_pipeline.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("lint", "test", "quality", "trivy-source", "registry-up", "vault-up", "pending", "status"):
        sub.add_parser(name)
    sub.add_parser("build").add_argument("--tag", default=None)
    sub.add_parser("trivy-image").add_argument("ref")
    push = sub.add_parser("push")
    push.add_argument("ref")
    push.add_argument("--registry", default=None)
    for name in ("approve", "reject"):
        d = sub.add_parser(name)
        d.add_argument("release_id")
        d.add_argument("--approver", required=True)
        d.add_argument("--reason", required=True)
    rb = sub.add_parser("rollback")
    rb.add_argument("environment", choices=["production", "rehearsal"])
    rb.add_argument("--reason", required=True)
    a = p.parse_args(argv)
    actions = {
        "lint": checks.lint, "test": checks.unit_tests, "quality": checks.quality_gate, "trivy-source": checks.trivy_source,
        "registry-up": registry_up, "vault-up": vault_up, "pending": approval.pending,
        "status": lambda: {e: deploy.read_state(e) for e in load_config()["environments"]},
        "build": lambda: checks.build_image(a.tag or git_sha().replace("-dirty", ""), git_sha()),
        "trivy-image": lambda: checks.trivy_image(a.ref), "push": lambda: checks.push_image(a.ref, a.registry),
        "approve": lambda: approval.decide(a.release_id, True, a.approver, a.reason),
        "reject": lambda: approval.decide(a.release_id, False, a.approver, a.reason),
        "rollback": lambda: deploy.rollback(a.environment, a.reason),
    }
    try:
        print(json.dumps(actions[a.cmd](), indent=2, default=str))
    except (GateFailed, ValueError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
