"""
HashiCorp Vault client (KV v2) for deployment secrets.

The deploy step logs in with an AppRole that can only READ secret/rvce/<env>. `setup` (run once per Vault start)
creates the policy, the AppRole and the secrets; the root token is used only there.

  python -m release_pipeline.cli vault-up
"""

import json
import os
import secrets as pysecrets
from typing import Any, Dict, Optional

import requests

from release_pipeline.common import ROOT, GateFailed, load_config, run

VAULT_ENV = os.path.join(ROOT, "infra", "vault", ".env")          # root token for the local dev server (gitignored)
APPROLE_FILE = os.path.join(ROOT, "infra", "vault", ".approle.json")  # deployer credentials (gitignored)
CONTAINER = "rvce-vault"
IMAGE = "hashicorp/vault:2.2.2"


def _read_env(path: str) -> Dict[str, str]:
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return dict(line.strip().split("=", 1) for line in f if "=" in line and not line.startswith("#"))


def _write_private(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


class Vault:
    def __init__(self, addr: Optional[str] = None, token: Optional[str] = None, session: Any = None):
        cfg = load_config()["vault"]
        self.addr, self.mount, self.prefix = addr or os.getenv("VAULT_ADDR", cfg["addr"]), cfg["kv_mount"], cfg["path_prefix"]
        self.token = token
        self.http = session or requests.Session()

    def _call(self, method: str, path: str, ok=(200, 204), **kw) -> Dict[str, Any]:
        headers = {"X-Vault-Token": self.token} if self.token else {}
        r = self.http.request(method, f"{self.addr}/v1/{path}", headers=headers, timeout=10, **kw)
        if r.status_code not in ok:
            raise GateFailed(f"vault {method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else {}

    def healthy(self) -> bool:
        try:
            return self.http.get(f"{self.addr}/v1/sys/health", timeout=3).status_code == 200
        except requests.RequestException:
            return False

    def login_approle(self, role_id: str, secret_id: str) -> "Vault":
        self.token = self._call("POST", "auth/approle/login", json={"role_id": role_id, "secret_id": secret_id})["auth"]["client_token"]
        return self

    def read(self, environment: str) -> Dict[str, str]:
        return self._call("GET", f"{self.mount}/data/{self.prefix}/{environment}")["data"]["data"]

    def write(self, environment: str, data: Dict[str, str]) -> None:
        self._call("POST", f"{self.mount}/data/{self.prefix}/{environment}", json={"data": data})


def environment_secrets(environment: str) -> Dict[str, str]:
    """Secrets for a deployment, read from Vault with the read-only AppRole."""
    if not os.path.isfile(APPROLE_FILE):
        raise GateFailed("Vault AppRole not set up: run `python -m release_pipeline.cli vault-up`")
    with open(APPROLE_FILE) as f:
        creds = json.load(f)
    data = Vault().login_approle(creds["role_id"], creds["secret_id"]).read(environment)
    missing = [k for k in ("INFERENCE_API_KEY", "CLEARML_API_ACCESS_KEY", "CLEARML_API_SECRET_KEY") if not data.get(k)]
    if missing:
        raise GateFailed(f"Vault secret for '{environment}' is missing {missing}")
    return data


def start_server() -> None:
    """Local Vault dev server (in memory: run setup again after it restarts)."""
    env = _read_env(VAULT_ENV)
    if "VAULT_ROOT_TOKEN" not in env:
        env["VAULT_ROOT_TOKEN"] = pysecrets.token_hex(24)
        _write_private(VAULT_ENV, f"VAULT_ROOT_TOKEN={env['VAULT_ROOT_TOKEN']}\n")
    state = run(["docker", "ps", "-a", "--filter", f"name=^{CONTAINER}$", "--format", "{{.State}}"]).stdout.strip()
    if state == "running":
        return
    if state:
        run(["docker", "rm", "-f", CONTAINER])
    _write_private(VAULT_ENV + ".docker",
                   f"VAULT_DEV_ROOT_TOKEN_ID={env['VAULT_ROOT_TOKEN']}\nVAULT_DEV_LISTEN_ADDRESS=0.0.0.0:8200\n")
    run(["docker", "run", "-d", "--name", CONTAINER, "--restart", "unless-stopped", "--cap-add", "IPC_LOCK",
         "-p", "127.0.0.1:8200:8200", "--env-file", VAULT_ENV + ".docker", IMAGE, "server", "-dev"])


def setup(clearml_env_file: str = os.path.join(ROOT, "infra", "clearml-server", ".env")) -> Dict[str, Any]:
    """Idempotent: policy + AppRole + per-environment secrets (existing secrets are kept)."""
    token = _read_env(VAULT_ENV).get("VAULT_ROOT_TOKEN")
    admin = Vault(token=token)
    if "approle/" not in admin._call("GET", "sys/auth").get("data", {}):
        admin._call("POST", "sys/auth/approle", json={"type": "approle"})
    policy = f'path "{admin.mount}/data/{admin.prefix}/*" {{ capabilities = ["read"] }}'
    admin._call("PUT", "sys/policies/acl/rvce-deployer", json={"policy": policy})
    admin._call("POST", "auth/approle/role/rvce-deployer", json={"token_policies": ["rvce-deployer"], "token_ttl": "15m"})
    role_id = admin._call("GET", "auth/approle/role/rvce-deployer/role-id")["data"]["role_id"]
    secret_id = admin._call("POST", "auth/approle/role/rvce-deployer/secret-id")["data"]["secret_id"]
    _write_private(APPROLE_FILE, json.dumps({"role_id": role_id, "secret_id": secret_id}))
    clearml = _read_env(clearml_env_file)
    written = []
    for environment in load_config()["environments"]:
        try:
            admin.read(environment)
        except GateFailed:
            admin.write(environment, {"INFERENCE_API_KEY": pysecrets.token_hex(24),
                                      "CLEARML_API_ACCESS_KEY": clearml.get("CLEARML_API_ACCESS_KEY", ""),
                                      "CLEARML_API_SECRET_KEY": clearml.get("CLEARML_API_SECRET_KEY", "")})
            written.append(environment)
    return {"approle": "rvce-deployer", "secrets_created": written}
