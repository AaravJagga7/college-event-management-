"""
ClearML PipelineController:

  load_data (lakeFS branch/commit) -> validate_data -> build_features
      -> train_{attendance,budget,room} -> evaluate_{...} -> register_{...} -> compare_{...}

Run modes (all runs are logged to the ClearML server):
  python -m mlops_clearml.pipeline                 # controller here, every step on the 'default' queue (clearml-agent)
  python -m mlops_clearml.pipeline --local         # controller and steps as local subprocesses (no agent needed)
  python -m mlops_clearml.pipeline --remote        # controller on 'services' too; needs the code committed + pushed,
                                                   # because the agent clones the repo for the controller task
  python -m mlops_clearml.pipeline --ref <branch|tag|commit>   # train on a specific lakeFS ref
"""

import argparse
import os

from mlops_clearml.config import PROJECT_ROOT, load_config


def build_pipeline(cfg=None, lakefs_ref=None, promotion_mode=None):
    from clearml import PipelineController
    from mlops_clearml import steps

    cfg = cfg or load_config()
    c, lk = cfg["clearml"], cfg["lakefs"]
    pipe = PipelineController(name=c["pipeline_name"], project=c["project"], version=c["pipeline_version"],
                              add_pipeline_tags=True, abort_on_failure=True)
    pipe.add_parameter("lakefs_repository", lk["repository"], "lakeFS repository")
    pipe.add_parameter("lakefs_ref", lakefs_ref or lk["ref"], "lakeFS branch, tag or commit to train on")
    pipe.add_parameter("promotion_mode", promotion_mode or cfg["promotion"].get("mode", "challenger"),
                       "challenger (compare + human approval) | auto")
    pipe.set_default_execution_queue(c["steps_queue"])

    pipe.add_function_step(
        "load_data", steps.load_data, task_type="data_processing", cache_executed_step=False,
        function_kwargs={"lakefs_repository": "${pipeline.lakefs_repository}", "lakefs_ref": "${pipeline.lakefs_ref}",
                         "raw_path": lk["raw_path"], "processed_path": lk["processed_path"]},
        function_return=["raw_df", "processed_df", "lakefs_commit"])
    pipe.add_function_step(
        "validate_data", steps.validate_data, task_type="qc", parents=["load_data"],
        function_kwargs={"raw_df": "${load_data.raw_df}", "lakefs_commit": "${load_data.lakefs_commit}"},
        function_return=["validated_df"])
    pipe.add_function_step(
        "build_features", steps.build_features, task_type="data_processing", parents=["validate_data"],
        function_kwargs={"raw_df": "${validate_data.validated_df}", "processed_df": "${load_data.processed_df}",
                         "lakefs_commit": "${load_data.lakefs_commit}"},
        function_return=["features_df"])

    for key in cfg["models"]:
        pipe.add_function_step(
            f"train_{key}", steps.train_model, task_type="training", parents=["build_features"],
            function_kwargs={"features_df": "${build_features.features_df}", "model_key": key,
                             "lakefs_commit": "${load_data.lakefs_commit}"},
            function_return=["model"])
        pipe.add_function_step(
            f"evaluate_{key}", steps.evaluate_model, task_type="testing", parents=[f"train_{key}"],
            function_kwargs={"features_df": "${build_features.features_df}", "model": f"${{train_{key}.model}}",
                             "model_key": key, "lakefs_commit": "${load_data.lakefs_commit}"},
            function_return=["evaluation"])
        pipe.add_function_step(
            f"register_{key}", steps.register_model, task_type="custom", parents=[f"evaluate_{key}"],
            function_kwargs={"features_df": "${build_features.features_df}", "model": f"${{train_{key}.model}}",
                             "evaluation": f"${{evaluate_{key}.evaluation}}", "model_key": key,
                             "lakefs_commit": "${load_data.lakefs_commit}",
                             "lakefs_repository": "${pipeline.lakefs_repository}",
                             "promotion_mode": "${pipeline.promotion_mode}"},
            function_return=["registration"])
        pipe.add_function_step(
            f"compare_{key}", steps.compare_challenger, task_type="qc", parents=[f"register_{key}"],
            function_kwargs={"registration": f"${{register_{key}.registration}}", "model_key": key},
            function_return=["comparison"])

    # faculty allocation ranker (independent branch, same lakeFS ref + promotion mode)
    from faculty_allocation import pipeline_steps as fsteps
    pipe.add_function_step(
        "load_faculty_data", fsteps.load_faculty_data, task_type="data_processing", cache_executed_step=False,
        function_kwargs={"lakefs_repository": "${pipeline.lakefs_repository}", "lakefs_ref": "${pipeline.lakefs_ref}"},
        function_return=["roster", "profiles", "events", "lakefs_commit"])
    fdata = {"roster": "${load_faculty_data.roster}", "profiles": "${load_faculty_data.profiles}",
             "events": "${load_faculty_data.events}", "lakefs_commit": "${load_faculty_data.lakefs_commit}"}
    pipe.add_function_step("train_faculty", fsteps.train_faculty, task_type="training", parents=["load_faculty_data"],
                           function_kwargs=fdata, function_return=["model"])
    pipe.add_function_step("evaluate_faculty", fsteps.evaluate_faculty, task_type="testing", parents=["train_faculty"],
                           function_kwargs={**fdata, "model": "${train_faculty.model}"}, function_return=["evaluation"])
    pipe.add_function_step(
        "register_faculty", fsteps.register_faculty, task_type="custom", parents=["evaluate_faculty"],
        function_kwargs={"model": "${train_faculty.model}", "evaluation": "${evaluate_faculty.evaluation}",
                         "lakefs_commit": "${load_faculty_data.lakefs_commit}",
                         "lakefs_repository": "${pipeline.lakefs_repository}", "promotion_mode": "${pipeline.promotion_mode}"},
        function_return=["registration"])
    pipe.add_function_step("compare_faculty", fsteps.compare_faculty, task_type="qc", parents=["register_faculty"],
                           function_kwargs={"registration": "${register_faculty.registration}"}, function_return=["comparison"])

    # event -> department router (separate model; assigns college events/conferences to a department's teachers)
    from faculty_allocation import router_steps as rsteps
    pipe.add_function_step(
        "load_router_data", rsteps.load_router_data, task_type="data_processing", cache_executed_step=False,
        function_kwargs={"lakefs_repository": "${pipeline.lakefs_repository}", "lakefs_ref": "${pipeline.lakefs_ref}"},
        function_return=["events", "lakefs_commit"])
    rdata = {"events": "${load_router_data.events}", "lakefs_commit": "${load_router_data.lakefs_commit}"}
    pipe.add_function_step("train_router", rsteps.train_router, task_type="training", parents=["load_router_data"],
                           function_kwargs=rdata, function_return=["model"])
    pipe.add_function_step("evaluate_router", rsteps.evaluate_router, task_type="testing", parents=["train_router"],
                           function_kwargs={**rdata, "model": "${train_router.model}"}, function_return=["evaluation"])
    pipe.add_function_step(
        "register_router", rsteps.register_router, task_type="custom", parents=["evaluate_router"],
        function_kwargs={"model": "${train_router.model}", "evaluation": "${evaluate_router.evaluation}",
                         "lakefs_commit": "${load_router_data.lakefs_commit}",
                         "lakefs_repository": "${pipeline.lakefs_repository}", "promotion_mode": "${pipeline.promotion_mode}"},
        function_return=["registration"])
    pipe.add_function_step("compare_router", rsteps.compare_router, task_type="qc", parents=["register_router"],
                           function_kwargs={"registration": "${register_router.registration}",
                                            "events": "${load_router_data.events}"}, function_return=["comparison"])
    return pipe


def main(argv=None):
    p = argparse.ArgumentParser(description="RVCE ClearML training pipeline")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="controller and steps as local subprocesses")
    mode.add_argument("--remote", action="store_true", help="controller on the services queue (code must be pushed)")
    p.add_argument("--ref", default=None, help="lakeFS branch, tag or commit (default: config lakefs.ref)")
    p.add_argument("--mode", choices=["challenger", "auto"], default=None, help="promotion mode (default: config)")
    args = p.parse_args(argv)
    os.environ.setdefault("RVCE_PROJECT_ROOT", PROJECT_ROOT)
    cfg = load_config()
    pipe = build_pipeline(cfg, args.ref, args.mode)
    if args.local:
        pipe.start_locally(run_pipeline_steps_locally=True)
    elif args.remote:
        pipe.start(queue=cfg["clearml"]["controller_queue"])
    else:  # steps on clearml-agent workers
        pipe.start_locally(run_pipeline_steps_locally=False)
    print("pipeline finished")


if __name__ == "__main__":
    main()
