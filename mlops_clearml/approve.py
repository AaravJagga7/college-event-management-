"""
Manual approval, promotion and rollback for ClearML models.

  python -m mlops_clearml.approve list                                         # champions, challengers, archived
  python -m mlops_clearml.approve last-run                                     # pipeline step status + decisions
  python -m mlops_clearml.approve approve <model_id> --approver NAME --reason "..."
  python -m mlops_clearml.approve rollback <model_name> --approver NAME --reason "..."

Promotion rule: the challenger must carry `comparison-passed` (all gates in compare.py) AND a human
must add `approved` (this CLI, or the tag in the ClearML UI, picked up by the TriggerScheduler).
Then production moves to the challenger, the old champion is tagged `archived` (rollback target),
and the FastAPI service is told to /reload.
"""

import argparse
import json
from typing import Any, Dict

from mlops_clearml import registry
from mlops_clearml.config import load_config


def _spec_for(model_name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    return next(s for s in cfg["models"].values() if s["model_name"] == model_name)


def promote_if_approved(model_id: str, model_cls: Any = None, cfg: Dict[str, Any] = None,
                        notify=registry.notify_serving) -> Dict[str, Any]:
    if model_cls is None:
        from clearml import Model as model_cls
    cfg = cfg or load_config()
    model = model_cls(model_id)
    tags = model.tags or []
    if registry.PRODUCTION in tags:
        return {"model_id": model_id, "promoted": False, "reason": "already production"}
    if registry.APPROVED not in tags:
        return {"model_id": model_id, "promoted": False, "reason": "not approved"}
    if registry.COMPARISON_PASSED not in tags:
        return {"model_id": model_id, "promoted": False,
                "reason": "approved, but the champion-vs-challenger comparison has not passed"}
    in_production = registry.production_models(cfg["clearml"]["project"], model.name, model_cls)
    champion = in_production[0] if in_production else None
    approver = model.get_metadata("approved_by") or "clearml-ui"  # tag added directly in the ClearML UI
    reason = (f"approved by {approver}"
              f"{': ' + model.get_metadata('approval_reason') if model.get_metadata('approval_reason') else ''}; "
              f"comparison task {model.get_metadata('comparison_task_id') or '-'}")
    res = registry.promote(model, champion, reason=reason, approver=approver, other_production=in_production[1:])
    res["serving_reload"] = notify(cfg["promotion"].get("serving_reload_url"))
    return {**res, "promoted": True}


def print_last_run(cfg: Dict[str, Any]) -> None:
    """Status of the newest pipeline run's steps, read back from ClearML (works for agent-executed steps)."""
    from clearml.backend_api.session.client import APIClient
    c = APIClient()
    ctrl = c.tasks.get_all(name=f"^{cfg['clearml']['pipeline_name']}", type=["controller"], order_by=["-created"],
                           only_fields=["id", "name", "status"], page_size=1, page=0)
    if not ctrl:
        print("no pipeline runs yet"); return
    ctrl = ctrl[0]
    print(f"{ctrl.name}  [{ctrl.status}]  http://localhost:8080/pipelines/*/experiments/{ctrl.id}")
    steps = c.tasks.get_all(parent=ctrl.id, only_fields=["name", "status", "last_worker", "hyperparams"], order_by=["created"])
    for t in steps:
        hp = t.hyperparams or {}
        val = lambda sec, key, hp=hp: getattr((hp.get(sec) or {}).get(key), "value", "")  # noqa: E731
        print(f"  {t.name:<22} {str(t.status):<10} worker={t.last_worker or 'local':<13} "
              f"lakefs={val('lakefs', 'commit_id')[:12]:<12} {val('registry', 'decision')}")


def main(argv=None):
    p = argparse.ArgumentParser(description="ClearML model approval / promotion / rollback")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("last-run")
    a = sub.add_parser("approve")
    a.add_argument("model_id")
    a.add_argument("--approver", required=True)
    a.add_argument("--reason", required=True)
    r = sub.add_parser("rollback")
    r.add_argument("model_name", help="e.g. budget-regressor")
    r.add_argument("--approver", required=True)
    r.add_argument("--reason", required=True)
    args = p.parse_args(argv)

    from clearml import Model
    cfg = load_config()
    if args.cmd == "last-run":
        print_last_run(cfg)
    elif args.cmd == "list":
        shown = {registry.PRODUCTION, registry.CHALLENGER, registry.ARCHIVED, registry.PENDING, registry.APPROVED,
                 registry.COMPARISON_PASSED, registry.COMPARISON_FAILED}
        specs = list(cfg["models"].values()) + [cfg["faculty"], cfg["event_router"]]
        for spec in specs:
            for m in Model.query_models(project_name=cfg["clearml"]["project"], model_name=spec["model_name"], max_results=30):
                if m.name == spec["model_name"] and shown & set(m.tags or []):
                    metric = json.loads(m.get_metadata("metrics") or "{}").get(spec["primary_metric"])
                    print(f"{m.name:<26} {m.id}  {spec['primary_metric']}={metric!s:<10.8}  "
                          f"tags={[t for t in m.tags if not t.startswith('lakefs:')]}")
    elif args.cmd == "approve":
        model = Model(args.model_id)
        if registry.COMPARISON_PASSED not in (model.tags or []):
            raise SystemExit(f"refusing to approve {args.model_id}: it has not passed the champion-vs-challenger "
                             f"comparison (tags: {model.tags}). Run: python -m mlops_clearml.compare")
        print(registry.approve(model, approver=args.approver, reason=args.reason))
        print(promote_if_approved(args.model_id))
    elif args.cmd == "rollback":
        res = registry.rollback(cfg["clearml"]["project"], args.model_name, approver=args.approver, reason=args.reason)
        res["serving_reload"] = registry.notify_serving(cfg["promotion"].get("serving_reload_url"))
        print(res)


if __name__ == "__main__":
    main()
