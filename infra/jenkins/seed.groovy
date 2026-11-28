// Job DSL seed (run by JCasC at startup and on configuration reload).
// The pipeline definition is read from the project's Jenkinsfile (repo mounted read-only at /repo),
// so editing the Jenkinsfile + reloading configuration updates the job.
pipelineJob('rvce-mlops-pipeline') {
    displayName('rvce-mlops-pipeline')
    description('RVCE event-intelligence MLOps CI: tests, ClearML pipeline checks, Grafana dashboard, inference image. Runs on the mac-host agent against the project working tree.')
    logRotator { numToKeep(100) }
    properties { disableConcurrentBuilds() }
    definition {
        cps {
            script(new File('/repo/Jenkinsfile').text)
            sandbox(true)
        }
    }
}
